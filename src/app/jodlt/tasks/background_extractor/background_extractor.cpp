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

#include "background_extractor.h"

namespace GryFlux
{
    // int BackgroundExtractor::call_count = 0;

    void BackgroundExtractor::update_enc(cv::Mat new_enc)
    {
        prev_img_enc_ = next_img_enc_;
        next_img_enc_ = new_enc;
    }

    cv::Mat BackgroundExtractor::warp_image(const cv::Mat &image, const cv::Mat &homography, cv::Size output_size, int border)
    {
        cv::Mat result;
        // 变换图片是彩图还是灰度图
        int channels = image.channels();

        if (channels == 1)
        {
            cv::warpPerspective(image, result, homography, output_size, cv::INTER_NEAREST, cv::BORDER_CONSTANT, cv::Scalar(border));
        }
        else if (channels == 3)
        {
            cv::warpPerspective(image, result, homography, output_size, cv::INTER_NEAREST, cv::BORDER_CONSTANT, cv::Scalar(border, border, border));
        }
        else
        {
            std::cerr << "Unsupported number of channels: " << channels << std::endl;
            return cv::Mat();
        }

        return result;
    }

    cv::Mat BackgroundExtractor::create_overlap_mask_new(const cv::Mat &homography, const cv::Size &output_size, int kernel_size)
    {
        int channels = prev_img_enc_.channels();

        cv::Mat gray_prev_image;
        if (channels == 3)
        {
            cv::cvtColor(prev_img_enc_, gray_prev_image, cv::COLOR_BGR2GRAY);
        }
        else
        {
            gray_prev_image = prev_img_enc_;
        }

        cv::Mat transformed_temp = warp_image(gray_prev_image, homography, output_size, 0);

        cv::Mat valid_mask = cv::Mat::ones(gray_prev_image.size(), CV_8UC1) * 255;
        cv::Mat warped_valid_mask;
        cv::warpPerspective(valid_mask, warped_valid_mask, homography, output_size, cv::INTER_NEAREST, cv::BORDER_CONSTANT, 0);

        // 输出的掩码图像其中为0的位置是需要提取的
        return warped_valid_mask;
    }

    std::unique_ptr<uint8_t[]> BackgroundExtractor::create_buffer_from_mask(const cv::Mat &image, const cv::Mat &mask, size_t &buffer_size)
    {
        size_t count = 0; // 总的字节数
        cv::Mat mask_8u;  // 8位的掩码图像

        // 如果掩码图像不是8位的，转换为8位的
        if (mask.type() != CV_8UC1)
        {
            mask.convertTo(mask_8u, CV_8UC1);
        }
        else
        {
            mask_8u = mask;
        }

        // 计算掩码图像中为0的像素点的个数
        for (int y = 0; y < mask_8u.rows; ++y)
        {
            for (int x = 0; x < mask_8u.cols; ++x)
            {
                if (mask_8u.at<uchar>(y, x) == 0)
                {
                    count++;
                }
            }
        }

        // 创建一个缓冲区，大小为count
        std::unique_ptr<uint8_t[]> buffer = std::make_unique<uint8_t[]>(count);

        // 将掩码图像中为0的像素点的值存入缓冲区
        size_t index = 0;
        for (int y = 0; y < mask_8u.rows; ++y)
        {
            for (int x = 0; x < mask_8u.cols; ++x)
            {
                if (mask_8u.at<uchar>(y, x) == 0)
                {
                    buffer[index++] = image.at<uchar>(y, x);
                }
            }
        }

        buffer_size = count;

        return buffer;
    }

    std::shared_ptr<DataObject> BackgroundExtractor::process(const std::vector<std::shared_ptr<DataObject>> &inputs)
    {
        if (inputs.size() < 2)
            return nullptr;

        // inputs[0]:xfeat结果
        // inputs[1]:压缩图像
        auto homographyRes = std::dynamic_pointer_cast<DataPackage>(inputs[0]);
        auto compressImageRes = std::dynamic_pointer_cast<DataPackage>(inputs[1]);

        // 默认输出结果向第一个输入对齐
        auto result = std::dynamic_pointer_cast<DataPackage>(inputs[0]);

        if (!homographyRes || !compressImageRes)
        {
            return nullptr;
        }

        if (is_key_frame_mode_)
        {
            // 提取前景
            if (homographyRes->is_keyframe())
            {
                result->set_background(compressImageRes->get_imgcode(), 135 * 160);
            }
            else
            {
                result->set_background(compressImageRes->get_imgcode(), 0);
            }

            return result;
        }
        else
        {
            // 获取H矩阵
            cv::Mat_<float> H_prev2next(3, 3);
            Homography homography = homographyRes->get_homography();
            for (int i = 0; i < 9; ++i)
            {
                H_prev2next(i / 3, i % 3) = homography.h[i];
            }

            // 获取当前图像的编码
            cv::Mat image(code_height_, code_width_, CV_8UC1, const_cast<uint8_t *>(compressImageRes->get_imgcode()));

            // 提取前景
            if (homographyRes->is_keyframe())
            {
                next_img_enc_ = image;
                result->set_background(compressImageRes->get_imgcode(), 135 * 160);
                return result;
            }
            else
            {
                prev_img_enc_ = next_img_enc_;
                next_img_enc_ = image;

                // 如果前一帧为空，说明有问题，将当前所有code发送
                if (prev_img_enc_.empty())
                {
                    result->set_background(compressImageRes->get_imgcode(), 135 * 160);
                    result->set_keyframe(true);
                    // return result;
                }
                else
                {
                    cv::Mat h_down = (cv::Mat_<float>(3, 3) << 0.125, 0, 0, 0, 0.125, 0, 0, 0, 1);
                    cv::Mat h_up = (cv::Mat_<float>(3, 3) << 8, 0, 0, 0, 8, 0, 0, 0, 1);
                    cv::Mat h_sample = h_down * H_prev2next * h_up;
                    cv::Mat downsampled_mask = create_overlap_mask_new(h_sample, prev_img_enc_.size(), 8);

                    cv::Mat overlap_mask = downsampled_mask; // 获取到掩码矩阵

                    size_t buffer_size = 0;

                    // 获取当前图像的编码
                    std::unique_ptr<uint8_t[]> buffer = create_buffer_from_mask(next_img_enc_, overlap_mask, buffer_size);

                    result->set_foreground(buffer.get(), buffer_size);
                    // return result;
                }
            }
        }
        return result;
    }
}
