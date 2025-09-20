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

#include "img_compressor.h"

namespace GryFlux
{
    ImageCompressor::ImageCompressor(CUDAUnifiedAllocator *allocator, const std::string &models_path)
        : allocator_(allocator)
    {
        cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
        vqvae_runner_ = new TrtInference(models_path.c_str(), stream_, false);
        vqvae_runner_->getInputTensors(vqvae_inputs_);
        vqvae_runner_->getOutputTensors(vqvae_outputs_);
        for (auto iter = vqvae_outputs_.begin(); iter != vqvae_outputs_.end(); ++iter)
        {
            size_t size = shapeToNumElement(iter->second.shape) * dataTypeToSize(iter->second.dtype);
            iter->second.data = allocator_->malloc(size);
        }
        vqvae_runner_->bindOutputBuffer(vqvae_outputs_);

        // 模型热身 要不然推理第一张图片会很慢
        warm_buffer_ptr = allocator_->malloc(shapeToNumElement(vqvae_inputs_["input"].shape) * dataTypeToSize(vqvae_inputs_["input"].dtype));
        vqvae_inputs_["input"].data = warm_buffer_ptr;
        vqvae_runner_->bindInputBuffer(vqvae_inputs_);
        vqvae_runner_->process();
        LOG.debug("[ImageCompressor] ImageCompressor initialized");
    }
    ImageCompressor::~ImageCompressor()
    {
        for (auto iter = vqvae_outputs_.begin(); iter != vqvae_outputs_.end(); ++iter)
        {
            allocator_->free(iter->second.data);
        }
        allocator_->free(warm_buffer_ptr);
        delete vqvae_runner_;
    }
    std::shared_ptr<DataObject> ImageCompressor::process(const std::vector<std::shared_ptr<DataObject>> &inputs)
    {
        if (inputs.empty())
            return nullptr;

        auto input_data = std::dynamic_pointer_cast<DataPackage>(inputs[0]);
        if (!input_data || input_data->get_rgb().empty())
        {
            return nullptr;
        }
        vqvae_inputs_["input"].data = input_data->get_rgb().data;
        vqvae_runner_->bindInputBuffer(vqvae_inputs_);
        vqvae_runner_->process();
        cudaStreamSynchronize(stream_);
        input_data->set_imgcode(reinterpret_cast<uint8_t *>(vqvae_outputs_["encodings"].data),
                                shapeToNumElement(vqvae_outputs_["encodings"].shape) * dataTypeToSize(vqvae_outputs_["encodings"].dtype));
        return input_data;
    }
}
