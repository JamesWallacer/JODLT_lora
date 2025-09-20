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
#include "xfeat_extractor.h"
#include <dlfcn.h>

namespace GryFlux
{
    XfeatExtractor::XfeatExtractor(CUDAUnifiedAllocator *allocator, const std::map<std::string, std::string> &models_path, const bool &is_key_frame_mode) : allocator_(allocator), models_path_(models_path), is_key_frame_mode_(is_key_frame_mode)
    {
        cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
        dlopen(models_path_["plugin_lib"].c_str(), RTLD_NOW);
        xfeat_runner_ = new TrtInference(models_path_["xfeat"].c_str(), stream_, false);
        match_runner_ = new TrtInference(models_path_["match"].c_str(), stream_, false);

        xfeat_runner_->getInputTensors(xfeat_inputs_);
        xfeat_runner_->getOutputTensors(xfeat_outputs_);

        match_runner_->getInputTensors(match_inputs_);
        match_runner_->getOutputTensors(match_outputs_);

        for (auto iter = xfeat_outputs_.begin(); iter != xfeat_outputs_.end(); ++iter)
        {
            size_t size = shapeToNumElement(iter->second.shape) * dataTypeToSize(iter->second.dtype);
            iter->second.data = allocator_->malloc(size);
        }
        {
            size_t size = shapeToNumElement(xfeat_outputs_["mkpts"].shape) * dataTypeToSize(xfeat_outputs_["mkpts"].dtype);
            match_inputs_["kp1"].data = allocator_->malloc(size);
        }
        {
            size_t size = shapeToNumElement(xfeat_outputs_["feats"].shape) * dataTypeToSize(xfeat_outputs_["feats"].dtype);
            match_inputs_["dec1"].data = allocator_->malloc(size);
        }

        match_inputs_["kp2"].data = xfeat_outputs_["mkpts"].data;
        match_inputs_["dec2"].data = xfeat_outputs_["feats"].data;

        for (auto iter = match_outputs_.begin(); iter != match_outputs_.end(); ++iter)
        {
            iter->second.shape = match_inputs_["kp1"].shape;
            size_t size = shapeToNumElement(iter->second.shape) * dataTypeToSize(iter->second.dtype);
            iter->second.data = allocator_->malloc(size);
        }

        xfeat_runner_->bindOutputBuffer(xfeat_outputs_);
        LOG.debug("[XfeatExtractor] XfeatExtractor initialized");

        match_runner_->bindInputBuffer(match_inputs_);
        match_runner_->bindOutputBuffer(match_outputs_);
        LOG.debug("[XfeatExtractor] XfeatExtractor initialized");

        // match_runner_->warmup();
        // xfeat_runner_->warmup();
    }

    std::shared_ptr<DataObject> XfeatExtractor::process(const std::vector<std::shared_ptr<DataObject>> &inputs)
    {
        if (inputs.empty())
            return nullptr;

        auto input_data = std::dynamic_pointer_cast<DataPackage>(inputs[0]);

        if (!input_data || input_data->get_rgb().empty())
        {
            return nullptr;
        }

        xfeat_inputs_["image"].data = input_data->get_rgb().data;
        xfeat_runner_->bindInputBuffer(xfeat_inputs_);
        xfeat_runner_->process();

        if (!input_data->is_keyframe())
        {
            match_runner_->process();
            cv::Point2i *pts1 = reinterpret_cast<cv::Point2i *>(match_outputs_["mkp1"].data);
            auto mkps1 = std::vector<cv::Point2i>(pts1, pts1 + *reinterpret_cast<int *>(match_outputs_["k_num"].data));

            cv::Point2i *pts2 = reinterpret_cast<cv::Point2i *>(match_outputs_["mkp2"].data);
            auto mkps2 = std::vector<cv::Point2i>(pts2, pts2 + *reinterpret_cast<int *>(match_outputs_["k_num"].data));

            cudaStreamSynchronize(stream_);
            auto H = cv::findHomography(mkps1, mkps2, cv::RANSAC, 5.0, {});

            std::shared_ptr<float[]> h(new float[9], std::default_delete<float[]>());

            h[0] = h[4] = h[8] = 1.0f;
            if (!H.empty())
            {
                // H 的类型通常为 CV_64F，转换为 float
                for (int i = 0; i < 3; ++i)
                {
                    for (int j = 0; j < 3; ++j)
                    {
                        h[i * 3 + j] = static_cast<float>(H.at<double>(i, j));
                    }
                }
            }
            input_data->set_homography(h.get());
        }
        else
        {
            float h[9] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
            input_data->set_homography(h);
        }

        // 关键帧模式 需要对关键帧的输出进行持久化
        if (!is_key_frame_mode_ || input_data->is_keyframe())
        {
            cudaMemcpyAsync(match_inputs_["kp1"].data, xfeat_outputs_["mkpts"].data, shapeToNumElement(xfeat_outputs_["mkpts"].shape) * dataTypeToSize(xfeat_outputs_["mkpts"].dtype), cudaMemcpyDeviceToDevice, stream_);
            cudaMemcpyAsync(match_inputs_["dec1"].data, xfeat_outputs_["feats"].data, shapeToNumElement(xfeat_outputs_["feats"].shape) * dataTypeToSize(xfeat_outputs_["feats"].dtype), cudaMemcpyDeviceToDevice, stream_);
        }

        return input_data;
    }

    XfeatExtractor::~XfeatExtractor()
    {
        for (auto iter = match_outputs_.begin(); iter != match_outputs_.end(); ++iter)
        {
            allocator_->free(iter->second.data);
        }

        for (auto iter = match_inputs_.begin(); iter != match_inputs_.end(); ++iter)
        {
            allocator_->free(iter->second.data);
        }

        delete xfeat_runner_;
        delete match_runner_;
        cudaStreamDestroy(stream_);
    }
}
