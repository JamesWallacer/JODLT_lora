# CUDA Unified Allocator

## 概述

CUDA Unified Allocator 是一个高性能、线程安全的内存分配器，专为 NVIDIA Jetson AGX Orin 等支持 CUDA 统一内存的平台优化设计。该分配器提供了 CPU 和 GPU 之间无缝共享内存的能力，同时通过内存池化和智能预取机制显著提升了内存管理效率。

## 设计理念

CUDA Unified Allocator 的设计基于以下核心理念：

1. **统一内存访问**：利用 CUDA 统一内存架构，允许 CPU 和 GPU 透明地访问同一内存空间，无需显式的内存拷贝操作。
2. **内存池化**：通过重用已分配的内存块，减少频繁分配和释放操作的开销。
3. **智能预取**：针对大内存块实现自动预取，优化内存访问性能。
4. **线程安全**：支持多线程环境下的并发内存操作。
5. **内存对齐**：确保所有分配的内存按 128 字节对齐，优化 L2 缓存访问。

## 关键特性

### 内存池管理

分配器维护两个内存列表：
- **budgets_**：可用内存池，存储当前未使用的内存块
- **payouts_**：已分配内存池，跟踪当前正在使用的内存块

当请求分配内存时，分配器首先尝试从内存池中查找合适大小的内存块，而不是立即进行新的分配。这显著减少了频繁分配和释放操作的开销，特别是对于重复使用相似大小内存块的应用场景。

### 智能大内存块处理

分配器对大内存块（默认定义为 ≥ 1MB）采用特殊处理：
- 自动预取到当前活跃设备，优化访问性能
- 超大内存块（> 2MB）在释放时直接返回系统，而不放入内存池
- 提供 API 允许手动预取大内存块到 CPU 或 GPU

### 内存块元数据

每个分配的内存块都包含元数据，用于跟踪：
- 原始分配指针
- 内存块大小
- 是否为大内存块
- 当前所在设备 ID
- 最近使用状态

这些元数据支持智能内存管理决策，如预取优化和内存池管理。

### 内存对齐

所有分配的内存按 128 字节对齐，这与 AGX Orin 的 L2 缓存行大小匹配，有助于优化内存访问性能，减少缓存未命中。

### 线程安全

通过互斥锁机制确保在多线程环境中的安全操作，支持并发内存分配和释放。

### 多线程性能

支持多线程并发操作，在多线程测试中展现出良好的扩展性。

## 性能基准测试
详见[CUDA Unified Allocator 性能基准测试分析](./allocator_benchmark_performance.md)
## 使用场景

CUDA Unified Allocator 特别适合以下场景：

1. **混合 CPU/GPU 计算**：需要在 CPU 和 GPU 之间频繁共享数据的应用
2. **频繁内存分配/释放**：受益于内存池机制的应用
3. **小到中等大小内存操作**：分配器在这些场景下性能最优
4. **多线程环境**：需要线程安全内存管理的应用
5. **嵌入式 AI 系统**：如 Jetson 平台上的实时 AI 应用

## API 参考

### 构造函数

```cpp
CUDAUnifiedAllocator(const unsigned int size_compare_ratio = 192,
                     const size_t size_drop_threshold = 16);
```

- **size_compare_ratio**：内存块大小比较比率（0~256），用于决定内存池中块的重用策略
- **size_drop_threshold**：内存池大小阈值，超过此值时会触发内存块释放

### 主要方法

#### 内存分配

```cpp
void* malloc(size_t size);
```

分配指定大小的内存块，自动从内存池中查找或创建新的内存块。

#### 内存释放

```cpp
void free(void* ptr);
```

释放指定的内存块，小内存块会放回内存池以供重用，超大内存块会直接释放。

#### 清空内存池

```cpp
void clear();
```

清空内存池，释放所有未使用的内存块。

#### 内存预取

```cpp
bool prefetchMemory(void* ptr, int device_id);
```

将指定内存块预取到指定设备，优化访问性能。

```cpp
void prefetchLargeBlocksToDevice(int device_id);
```

将所有大内存块预取到指定 GPU 设备。

```cpp
void prefetchLargeBlocksToCPU();
```

将所有大内存块预取到 CPU。

## 使用示例

### 基本使用

```cpp
#include "utils/cuda_unified_allocator.h"

// 创建分配器实例
CUDAUnifiedAllocator allocator;

// 分配内存
void* ptr = allocator.malloc(1024);  // 分配 1KB 内存

// 使用内存
// ...

// 释放内存
allocator.free(ptr);
```

### 预取优化

```cpp
// 分配大内存块
void* large_ptr = allocator.malloc(10 * 1024 * 1024);  // 分配 10MB

// CPU 处理阶段 - 预取到 CPU
allocator.prefetchMemory(large_ptr, cudaCpuDeviceId);
// CPU 处理代码
// ...

// GPU 处理阶段 - 预取到 GPU
int current_device = getCurrentDevice();
allocator.prefetchMemory(large_ptr, current_device);
// GPU 处理代码
// ...

// 释放内存
allocator.free(large_ptr);
```

### 多线程环境

```cpp
// 分配器是线程安全的，可以在多线程环境中使用
CUDAUnifiedAllocator shared_allocator;

// 线程函数
void thread_function() {
    void* ptr = shared_allocator.malloc(4096);
    // 使用内存
    // ...
    shared_allocator.free(ptr);
}

// 创建多个线程
std::thread t1(thread_function);
std::thread t2(thread_function);
// ...

// 等待线程完成
t1.join();
t2.join();
// ...
```

## 性能优化建议

1. **内存大小选择**：
   - 对于频繁分配释放的小内存块，充分利用内存池机制
   - 对于大内存块，尽量减少分配释放频率

2. **预取策略**：
   - 在 CPU 密集处理前，将数据预取到 CPU
   - 在 GPU 计算前，将数据预取到 GPU
   - 对于混合计算，根据访问模式动态调整预取位置

3. **内存池参数调优**：
   - 对于内存使用模式已知的应用，可以调整 `size_compare_ratio` 和 `size_drop_threshold` 参数
   - 内存密集型应用可能需要更大的 `size_drop_threshold` 值

4. **对齐考虑**：
   - 分配器自动处理 128 字节对齐，无需手动对齐
   - 但在访问模式上，尽量遵循缓存友好的访问模式

## 限制与注意事项

1. **设备兼容性**：
   - 需要支持 CUDA 统一内存的设备
   - 预取功能需要设备支持 `cudaDevAttrConcurrentManagedAccess`

2. **内存开销**：
   - 每个分配的内存块都有额外的元数据开销
   - 内存池机制可能会暂时保留一些未使用的内存

3. **析构行为**：
   - 分配器析构时会检查是否有未释放的内存，如有则输出警告
   - 建议在应用程序结束前显式释放所有分配的内存

4. **错误处理**：
   - 分配失败时返回 nullptr
   - 释放非法指针时会输出错误日志并尝试安全释放

5. **多设备环境**：
   - 当前实现主要针对单 GPU 环境优化
   - 在多 GPU 环境中使用时，需要为每个设备创建单独的分配器实例

## 内部实现细节

### 内存块选择算法

当从内存池中查找合适的内存块时，分配器使用以下策略：

1. 遍历内存池中的所有块
2. 如果找到大小大于等于请求大小，且满足 `(block_size * size_compare_ratio) >> 8 <= requested_size` 的块，则使用该块
3. 如果内存池已满（超过 `size_drop_threshold`），则释放最大或最小的块，取决于哪个与请求大小差距更大

### 内存对齐实现

分配器在分配内存时会分配额外的空间用于元数据和对齐：

```cpp
size_t allocation_size = size + sizeof(UnifiedMemoryBlock) + GRYFLUX_CUDA_ALIGN;
```

然后使用 `alignPtr` 函数计算对齐的用户指针位置：

```cpp
void* user_ptr = alignPtr((unsigned char*)original_ptr + sizeof(UnifiedMemoryBlock), GRYFLUX_CUDA_ALIGN);
```

### 元数据存储

元数据存储在用户指针前面的内存位置，可以通过简单的指针算术找到：

```cpp
UnifiedMemoryBlock* metadata_location = (UnifiedMemoryBlock*)((unsigned char*)user_ptr - sizeof(UnifiedMemoryBlock));
```

同时，元数据也在全局注册表中维护，用于快速查找和管理。

## 总结

CUDA Unified Allocator 是一个专为 CUDA 统一内存优化的高性能内存分配器，通过内存池化、智能预取和线程安全设计，显著提升了 CPU/GPU 混合计算环境下的内存管理效率。基准测试结果表明，在小到中等大小内存操作和频繁分配释放场景中，该分配器相比标准 CUDA 托管内存分配具有明显的性能优势。
