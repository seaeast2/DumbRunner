#pragma once
#include <algorithm>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace dr {
// The caller owns partition 0. Every dispatch is a barrier, including exceptions.
class Workers {
    std::mutex mutex;
    std::condition_variable ready, complete;
    int count, pending=0;
    unsigned generation=0;
    bool stopping=false;
    std::function<void(int)> task;
    std::exception_ptr error;
    std::vector<std::thread> pool;
    void worker(int id) {
        unsigned seen=0;
        std::unique_lock lock(mutex);
        for (;;) {
            ready.wait(lock,[&]{ return stopping || seen!=generation; });
            if (stopping) return;
            seen=generation;
            lock.unlock();
            try { task(id); }
            catch (...) { std::lock_guard guard(mutex); error=std::current_exception(); }
            lock.lock();
            if (!--pending) complete.notify_one();
        }
    }
    void stop() {
        { std::lock_guard guard(mutex); stopping=true; }
        ready.notify_all();
        for (auto& t:pool) t.join();
    }
public:
    explicit Workers(int n):count(n) {
        try { for(int i=1;i<count;++i) pool.emplace_back([this,i]{ worker(i); }); }
        catch (...) { stop(); throw; }
    }
    ~Workers() { stop(); }
    template<class F> void rows(int rows,F&& f) {
        if (count==1 || rows<2) { f(0,rows); return; }
        {
            std::lock_guard guard(mutex);
            pending=count-1;
            error=nullptr;
            task=[&](int id) {
                int a=int(int64_t(rows)*id/count), b=int(int64_t(rows)*(id+1)/count);
                if (b>a) f(a,b);
            };
            ++generation;
        }
        ready.notify_all();
        try { task(0); }
        catch (...) { std::lock_guard guard(mutex); error=std::current_exception(); }
        std::unique_lock lock(mutex);
        complete.wait(lock,[&]{return !pending;});
        task={};
        if(error) std::rethrow_exception(error);
    }
};
}
