/*************************************************************************************************************************
 * Copyright 2025 Grifcc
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

#include "framework/processing_task.h"
#include "common/package.h"
#include "utils/tensorrt_inference.h"
#include "utils/logger.h"
#include "utils/cuda_unified_allocator.h"
namespace GryFlux
{
class ImageCompressor : public ProcessingTask
{
public:
    ImageCompressor(CUDAUnifiedAllocator *allocator, const std::string& models_path);
    ~ImageCompressor();
    std::shared_ptr<DataObject> process(const std::vector<std::shared_ptr<DataObject>> &inputs) override;
    
    CUDAUnifiedAllocator *allocator_;
    cudaStream_t stream_;
    TrtInference *vqvae_runner_;

    // vqvae input
    std::map<std::string, TrtTensor> vqvae_inputs_;
    // vqvae output
    std::map<std::string, TrtTensor> vqvae_outputs_;

    void* warm_buffer_ptr;

};
}