/*************************************************************************************************************************
 * Copyright 2025 FC
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
 * documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
 * WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
 * COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
 * OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 *************************************************************************************************************************/
#pragma once

#include "common/package.h"
#include <queue>
#include <vector>
#include <mutex>
#include <memory>

// 基于时间戳的比较器
struct PackageTimestampCompare {
    bool operator()(std::shared_ptr<DataPackage> a, std::shared_ptr<DataPackage> b) const {
        // 按照时间戳排序，小的时间戳优先（小顶堆）
        return a.get()->get_timestamp() > b.get()->get_timestamp();
    }
};

// 线程安全的优先队列包装器
class TimePriorQueue {
    public:
        void push(std::shared_ptr<DataPackage> package) {
            std::lock_guard<std::mutex> lock(mutex_);
            queue_.push(package);
        }
        
        bool empty() const {
            std::lock_guard<std::mutex> lock(mutex_);
            return queue_.empty();
        }
        
        std::shared_ptr<DataPackage> top() {
            std::lock_guard<std::mutex> lock(mutex_);
            if(queue_.empty()) {
                throw std::runtime_error("Queue is empty");
            }
            return queue_.top();
        }
        
        void pop() {
            std::lock_guard<std::mutex> lock(mutex_);
            if(!queue_.empty()) {
                queue_.pop();
            }
        }
        
        size_t size() const {
            std::lock_guard<std::mutex> lock(mutex_);
            return queue_.size();
        }
        
    private:
        std::priority_queue<std::shared_ptr<DataPackage>, 
                            std::vector<std::shared_ptr<DataPackage>>, 
                            PackageTimestampCompare> queue_;
        mutable std::mutex mutex_;
    };
    