#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <unistd.h>
#include <errno.h>
#include <stdint.h>
#include <atomic>
#include <thread>
#include <vector>
#include <mutex>
#include <condition_variable>
#include <algorithm>

namespace {

static inline bool pread_full(int fd, uint8_t* buf, size_t nbytes, off_t off) {
    size_t done = 0;
    while (done < nbytes) {
        ssize_t r = ::pread(fd, buf + done, nbytes - done, off + (off_t)done);
        if (r > 0) {
            done += (size_t)r;
        } else if (r == 0) {
            return false;
        } else if (errno == EINTR) {
            continue;
        } else {
            return false;
        }
    }
    return true;
}

class ThreadPool {
public:
    explicit ThreadPool(int n) : nthreads_(n), stop_(false), gen_(0), done_count_(0) {
        workers_.reserve(n);
        for (int i = 0; i < n; ++i) {
            workers_.emplace_back([this, i]() { this->worker_loop(i); });
        }
    }
    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    int run(const int64_t* fds, const int64_t* offs, uint8_t* out,
            Py_ssize_t N, Py_ssize_t row_bytes) {
        fds_ = fds;
        offs_ = offs;
        out_ = out;
        N_ = N;
        row_bytes_ = row_bytes;
        failed_idx_.store(-1, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mu_);
            done_count_ = 0;
            ++gen_;
        }
        cv_.notify_all();
        // Main thread also does work? Wait: worker threads do [0..nthreads_-1]
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [this]() { return done_count_ == nthreads_; });
        return failed_idx_.load(std::memory_order_relaxed);
    }

private:
    void worker_loop(int tid) {
        uint64_t my_gen = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this, &my_gen]() { return stop_ || gen_ != my_gen; });
                if (stop_) return;
                my_gen = gen_;
            }
            Py_ssize_t N = N_;
            Py_ssize_t chunk = (N + nthreads_ - 1) / nthreads_;
            Py_ssize_t lo = tid * chunk;
            Py_ssize_t hi = std::min(N, lo + chunk);
            Py_ssize_t rb = row_bytes_;
            for (Py_ssize_t i = lo; i < hi; ++i) {
                if (!pread_full((int)fds_[i], out_ + i * rb, (size_t)rb, (off_t)offs_[i])) {
                    int expected = -1;
                    failed_idx_.compare_exchange_strong(expected, (int)i);
                    break;
                }
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                ++done_count_;
                if (done_count_ == nthreads_) {
                    done_cv_.notify_one();
                }
            }
        }
    }

    int nthreads_;
    bool stop_;
    uint64_t gen_;
    int done_count_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    std::vector<std::thread> workers_;

    const int64_t* fds_ = nullptr;
    const int64_t* offs_ = nullptr;
    uint8_t* out_ = nullptr;
    Py_ssize_t N_ = 0;
    Py_ssize_t row_bytes_ = 0;
    std::atomic<int> failed_idx_{-1};
};

static ThreadPool* get_pool(int nthreads) {
    static std::mutex pmu;
    static ThreadPool* pool = nullptr;
    static int pool_n = 0;
    std::lock_guard<std::mutex> lk(pmu);
    if (!pool) {
        pool_n = std::max(1, std::min(nthreads, 32));
        pool = new ThreadPool(pool_n);
    }
    return pool;
}

static PyObject* py_pread_rows(PyObject* self, PyObject* args) {
    PyObject *fds_obj, *offs_obj, *out_obj;
    int num_threads = 8;
    if (!PyArg_ParseTuple(args, "OOO|i", &fds_obj, &offs_obj, &out_obj, &num_threads)) {
        return nullptr;
    }
    Py_buffer fds_buf, offs_buf, out_buf;
    if (PyObject_GetBuffer(fds_obj, &fds_buf, PyBUF_C_CONTIGUOUS) != 0) return nullptr;
    if (PyObject_GetBuffer(offs_obj, &offs_buf, PyBUF_C_CONTIGUOUS) != 0) {
        PyBuffer_Release(&fds_buf); return nullptr;
    }
    if (PyObject_GetBuffer(out_obj, &out_buf, PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE) != 0) {
        PyBuffer_Release(&fds_buf); PyBuffer_Release(&offs_buf); return nullptr;
    }
    if (fds_buf.ndim != 1 || offs_buf.ndim != 1 || out_buf.ndim != 2) {
        PyBuffer_Release(&fds_buf); PyBuffer_Release(&offs_buf); PyBuffer_Release(&out_buf);
        PyErr_SetString(PyExc_ValueError, "Expected 1D fds/offs and 2D out");
        return nullptr;
    }
    Py_ssize_t N = out_buf.shape[0];
    Py_ssize_t row_bytes = out_buf.shape[1];
    if (fds_buf.shape[0] != N || offs_buf.shape[0] != N ||
        fds_buf.itemsize != 8 || offs_buf.itemsize != 8 || out_buf.itemsize != 1) {
        PyBuffer_Release(&fds_buf); PyBuffer_Release(&offs_buf); PyBuffer_Release(&out_buf);
        PyErr_SetString(PyExc_ValueError, "Expected contiguous int64 fds/offs [N] and uint8 out [N, row_bytes]");
        return nullptr;
    }

    const int64_t* fds = static_cast<const int64_t*>(fds_buf.buf);
    const int64_t* offs = static_cast<const int64_t*>(offs_buf.buf);
    uint8_t* out = static_cast<uint8_t*>(out_buf.buf);
    int failed = -1;

    Py_BEGIN_ALLOW_THREADS
    if (N < 64 || num_threads <= 1) {
        for (Py_ssize_t i = 0; i < N; ++i) {
            if (!pread_full((int)fds[i], out + i * row_bytes, (size_t)row_bytes, (off_t)offs[i])) {
                failed = (int)i;
                break;
            }
        }
    } else {
        ThreadPool* pool = get_pool(num_threads);
        failed = pool->run(fds, offs, out, N, row_bytes);
    }
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&fds_buf);
    PyBuffer_Release(&offs_buf);
    PyBuffer_Release(&out_buf);

    if (failed >= 0) {
        PyErr_Format(PyExc_ValueError, "PLE pread failed at row index %d", failed);
        return nullptr;
    }
    Py_RETURN_NONE;
}

static PyMethodDef Methods[] = {
    {"pread_rows", py_pread_rows, METH_VARARGS, "Parallel pread of distinct PLE rows"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "ple_fast_pread",
    "Fast multi-threaded pread for PLE disk offload",
    -1,
    Methods
};

} // namespace

PyMODINIT_FUNC PyInit_ple_fast_pread(void) {
    return PyModule_Create(&moduledef);
}
