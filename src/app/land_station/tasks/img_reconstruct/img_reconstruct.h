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

#include "framework/processing_task.h"
#include "common/package.h"
#include <filesystem>
#include "utils/tensorrt_inference.h"
#include "utils/cuda_unified_allocator.h"

namespace GryFlux
{
    class ImgReconstruct : public ProcessingTask
    {
    public:
        ImgReconstruct(CUDAUnifiedAllocator *allocator,
                const int img_width, const int img_height,
                const int downsample_ratio, const bool &mode,
                const bool &is_key_frame_mode, const std::string &models_path) : allocator_(allocator),
                                                                                 code_width_(img_width / downsample_ratio),
                                                                                 code_height_(img_height / downsample_ratio),
                                                                                 downsample_ratio_(downsample_ratio),
                                                                                 mode_(mode),
                                                                                 is_key_frame_mode_(is_key_frame_mode)
        {
            cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
            vqvae_runner_ = new TrtInference(models_path.c_str(), stream_, false);
            vqvae_runner_->getInputTensors(vqvae_inputs_);
            vqvae_runner_->getOutputTensors(vqvae_outputs_);
            for (auto iter = vqvae_inputs_.begin(); iter != vqvae_inputs_.end(); ++iter)
            {
                size_t size = shapeToNumElement(iter->second.shape) * dataTypeToSize(iter->second.dtype);
                iter->second.data = allocator_->malloc(size);
            }
            for (auto iter = vqvae_outputs_.begin(); iter != vqvae_outputs_.end(); ++iter)
            {
                size_t size = shapeToNumElement(iter->second.shape) * dataTypeToSize(iter->second.dtype);
                iter->second.data = allocator_->malloc(size);
            }
            vqvae_runner_->bindOutputBuffer(vqvae_outputs_);

            // 模型热身 要不然推理第一张图片会很慢
            vqvae_runner_->bindInputBuffer(vqvae_inputs_);
            vqvae_runner_->process();
            LOG.debug("[ImageCompressor] ImageCompressor initialized");
        };
        ~ImgReconstruct()
        {
            for (auto iter = vqvae_inputs_.begin(); iter != vqvae_inputs_.end(); ++iter)
            {
                allocator_->free(iter->second.data);
            }
            for (auto iter = vqvae_outputs_.begin(); iter != vqvae_outputs_.end(); ++iter)
            {
                allocator_->free(iter->second.data);
            }
            delete vqvae_runner_;
        };
        std::shared_ptr<DataObject> process(const std::vector<std::shared_ptr<DataObject>> &inputs) override;

        cv::Mat warp_image(const cv::Mat &image, const cv::Mat &homography, cv::Size output_size, int border);
        Bbox get_transformed_points(Bbox &box, const cv::Mat &homography, int img_width, int img_height);
        std::unique_ptr<uint8_t[]> create_buffer(const cv::Mat &image, size_t &buffer_size);

        // std::string decoder_file_ = std::filesystem::current_path().string() + "/model/decoder.plan";
        // std::unique_ptr<TrtRunner> decoder_ = std::make_unique<TrtRunner>(decoder_file_, "Decoder");
        CUDAUnifiedAllocator *allocator_;
        const int code_width_;
        const int code_height_;
        const int downsample_ratio_;
        const bool mode_;              // 是否使用mask遮盖
        const bool is_key_frame_mode_; // 是否为关键帧模式

        cv::Mat_<float> H_ser = cv::Mat_<float>(3, 3);
        cv::Mat big_img;
        cv::Mat img_key = cv::Mat(135, 160, CV_8UC1);

        // 需要维护的两组数据
        cv::Mat prev_img_enc;
        cv::Mat next_img_enc;

        std::vector<Bbox> prev_image_obj_bbox;
        std::vector<Bbox> next_image_obj_bbox;

        // vqvae decoder
        cudaStream_t stream_;
        TrtInference *vqvae_runner_;
        // vqvae input
        std::map<std::string, TrtTensor> vqvae_inputs_;
        // vqvae output
        std::map<std::string, TrtTensor> vqvae_outputs_;
    };
}