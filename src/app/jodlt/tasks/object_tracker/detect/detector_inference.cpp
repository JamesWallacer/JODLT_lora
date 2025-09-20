/*************************************************************************************************************************
 * Copyright 2025 Grifcc&Kylin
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
#include "detector_inference.h"
#include <iostream>

DetectorInference::DetectorInference(const std::string &dla_model_path, const std::string &trt_model_path, int dla_core, cudaStream_t stream) : mStream(stream)
{
    mCuDLACtx = new cuDLAContextStandalone(dla_model_path.c_str(), dla_core);
    mCuDACtx = new GryFlux::TrtInference(trt_model_path.c_str(), mStream, true);

    input_buf_ = mCuDLACtx->getInputCudaBufferPtr(0);

    for (int i = 0; i < 3; i++)
    {
        dla_output_buf_.push_back(mCuDLACtx->getOutputCudaBufferPtr(i));
    }

    mCuDACtx->getInputTensors(trt_inputs_);
    mCuDACtx->getOutputTensors(trt_outputs_);

    trt_inputs_["/model/model.24/m.0/Conv_output_0"].data = dla_output_buf_[0];
    trt_inputs_["/model/model.24/m.1/Conv_output_0"].data = dla_output_buf_[1];
    trt_inputs_["/model/model.24/m.2/Conv_output_0"].data = dla_output_buf_[2];

    for (auto iter = trt_outputs_.begin(); iter != trt_outputs_.end(); ++iter)
    {
        size_t size = shapeToNumElement(iter->second.shape) * dataTypeToSize(iter->second.dtype);
        cudaMallocHost(&iter->second.data, size);
    }

    mCuDACtx->bindInputBuffer(trt_inputs_);
    mCuDACtx->bindOutputBuffer(trt_outputs_);

    mCuDACtx->warmup();
}

DetectorInference::~DetectorInference()
{
    if (mCuDLACtx)
    {
        delete mCuDLACtx;
        mCuDLACtx = nullptr;
    }

    if (mCuDACtx)
    {
        delete mCuDACtx;
        mCuDACtx = nullptr;
    }

    for (auto iter = trt_outputs_.begin(); iter != trt_outputs_.end(); ++iter)
    {
        cudaFreeHost(&iter->second.data);
    }
}

void DetectorInference::run(const int8_t *input_buffer, const int start_x, const int start_y, std::vector<ObjectInfo> &objects)
{
    // memcpy to dla input
    cudaMemcpyAsync(input_buf_, input_buffer, 704 * 704 * sizeof(int8_t), cudaMemcpyHostToDevice, mStream);
    mCuDLACtx->submitDLATask(mStream);
    mCuDACtx->process();
    cudaStreamSynchronize(mStream);
    // nums, bboxes, scores, classes
    int *nums = reinterpret_cast<int *>(trt_outputs_["nums"].data);
    float *bboxes = reinterpret_cast<float *>(trt_outputs_["bboxes"].data);
    float *scores = reinterpret_cast<float *>(trt_outputs_["scores"].data);
    int *classes = reinterpret_cast<int *>(trt_outputs_["classes"].data);
    for (int i = 0; i < nums[0]; i++)
    {
        ObjectInfo obj;
        obj.rect.x = bboxes[i * 4] + start_x;
        obj.rect.y = bboxes[i * 4 + 1] + start_y;
        obj.rect.w = bboxes[i * 4 + 2] - bboxes[i * 4];
        obj.rect.h = bboxes[i * 4 + 3] - bboxes[i * 4 + 1];
        obj.prob = scores[i];
        obj.label = classes[i];
        objects.push_back(obj);
    }
}
