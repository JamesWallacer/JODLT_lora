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

#include "readvideo_producer.h"
#include <filesystem>
#include <opencv2/opencv.hpp>
#include <vector>
#include <algorithm>

namespace GryFlux
{
    void ReadVideoProducer::run()
    {
        LOG.info("[ReadVideoProducer] Producer start");
        try
        {
            // 重新打开视频文件
            video_capture_ = cv::VideoCapture(video_path_);

            if (!video_capture_.isOpened())
            {
                LOG.error("[ReadVideoProducer] Failed to open video file: %s", video_path_.c_str());
                throw std::runtime_error("[ReadVideoProducer] Failed to open video file: " + video_path_);
            }

            // 获取视频的基本信息
            int frameWidth = static_cast<int>(video_capture_.get(cv::CAP_PROP_FRAME_WIDTH));
            int frameHeight = static_cast<int>(video_capture_.get(cv::CAP_PROP_FRAME_HEIGHT));
            fps_ = static_cast<int>(video_capture_.get(cv::CAP_PROP_FPS));
            frame_interval_ms_ = 1000 / fps_;
            int totalFrames = static_cast<int>(video_capture_.get(cv::CAP_PROP_FRAME_COUNT));

            LOG.info("[ReadVideoProducer] Video info - Width: %d, Height: %d, FPS: %d, Total Frames: %d",
                     frameWidth, frameHeight, fps_, totalFrames);

        }
        catch (const std::exception &e)
        {
            LOG.error("[ReadVideoProducer] Error opening video file: %s", e.what());
            exit(-1);
        }

        // 循环读取视频帧
        cv::Mat frame;
        while (running.load())
        {
            bool frameRead = video_capture_.read(frame);

            // 如果读取失败（视频结束）
            if (!frameRead)
            {
                LOG.info("[ReadVideoProducer] Reached end of video, restarting from beginning");
                break;
            }
            auto start_time = std::chrono::high_resolution_clock::now();
            auto input_data = std::make_shared<DataPackage>();
            // 读取RGB图片
            if (frame.empty())
            {
                LOG.error("[ReadVideoProducer] Empty frame encountered");
                frame = cv::Mat::zeros(1080, 1280, CV_8UC1);
            }
            cv::Mat rgb_img;
            cv::cvtColor(frame, rgb_img, cv::COLOR_BGR2GRAY);
            void *input_buffer;
            input_buffer = allocator->malloc(rgb_img.total() * rgb_img.elemSize());
            cv::Mat rgb_unify_mem = cv::Mat(rgb_img.size(), rgb_img.type(), input_buffer);
            memcpy(rgb_unify_mem.data, rgb_img.data, rgb_img.total() * rgb_img.elemSize());

            // 设置图像数据
            input_data->set_rgb(rgb_unify_mem);
            input_data->set_timestamp(frame_count_);
            if (frame_count_ % fps_ == 0)
            {
                input_data->set_keyframe(true);
            }
            else
            {
                input_data->set_keyframe(false);
            }
            // 添加到处理管道
            if (!addData(input_data))
            {
                LOG.error("[ReadVideoProducer] Failed to add input data to pipeline");
                break;
            }
            auto end_time = std::chrono::high_resolution_clock::now();
            auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);
            LOG.debug("[ReadVideoProducer] Added frame %d to pipeline, took %d ms", frame_count_, duration.count());

            frame_count_++;
            // 模拟帧率
            std::this_thread::sleep_for(std::chrono::milliseconds((frame_interval_ms_ < duration.count()) ? 0 : frame_interval_ms_ - duration.count()));
        }

        this->stop();
        LOG.info("[ReadVideoProducer] Producer finished, processed %d frames", frame_count_);
    }
};
