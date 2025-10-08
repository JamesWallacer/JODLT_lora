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
#include <atomic>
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
            if (video_opened_) {
                video_writer_.release();
                LOG.info("[ImgReconstruct] Video writer released: %s", video_path_.c_str());
            }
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

    // 新增
    private:
        std::atomic<uint64_t> frame_idx_{0};        // 并发安全
        std::string frames_dir_ = "outputs/frames"; // 统一目录

        cv::VideoWriter video_writer_;
        bool video_opened_ = false;
        std::string video_path_ = "outputs/recon.mp4"; // 可通过构造函数参数改
        double video_fps_ = 30.0;                      // 你期望的帧率
        cv::Size video_size_ = cv::Size(1280, 1080);   // 固定为你的重建尺寸

        void ensureVideoOpened_() {
            if (video_opened_) return;
            std::filesystem::create_directories(std::filesystem::path(video_path_).parent_path());
            // 推荐 mp4v，如需更高压缩可尝试 avc1/H264（取决于 OpenCV/FFmpeg 构建）
            int fourcc = cv::VideoWriter::fourcc('m','p','4','v');
            // 使用 isColor=true，统一写入 3 通道
            video_opened_ = video_writer_.open(video_path_, fourcc, video_fps_, video_size_, /*isColor=*/true);
            if (!video_opened_) {
                LOG.error("[ImgReconstruct] Failed to open video writer to %s", video_path_.c_str());
            } else {
                LOG.info("[ImgReconstruct] Video writer opened: %s @ %.2f FPS, %dx%d",
                        video_path_.c_str(), video_fps_, video_size_.width, video_size_.height);
            }
        }

        void appendFrameToVideo_(const cv::Mat &gray_1080x1280) {
            // 保守做法：统一转 BGR 再写（避免某些平台对单通道编码支持差）
            if (gray_1080x1280.empty()) return;
            if (gray_1080x1280.type() != CV_8UC1 ||
                gray_1080x1280.size() != video_size_) {
                LOG.error("[ImgReconstruct] Invalid frame shape/type for video writing. Expect 1080x1280 CV_8UC1.");
                return;
            }
            ensureVideoOpened_();
            if (!video_opened_) return;

            cv::Mat bgr;
            cv::cvtColor(gray_1080x1280, bgr, cv::COLOR_GRAY2BGR);
            video_writer_.write(bgr);
        }

        // // 析构时释放
        // ~ImgReconstruct() {
        //     // ... 原有释放逻辑
        //     if (video_opened_) {
        //         video_writer_.release();
        //         LOG.info("[ImgReconstruct] Video writer released: %s", video_path_.c_str());
        //     }
        // }

    };
}