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

#include "img_reconstruct.h"

namespace GryFlux
{

    cv::Mat ImgReconstruct::warp_image(const cv::Mat &image, const cv::Mat &homography, cv::Size output_size, int border)
    {
        cv::Mat warped_image;

        int channels = image.channels();

        if (channels == 1)
        {
            cv::warpPerspective(image, warped_image, homography, output_size, cv::INTER_NEAREST, cv::BORDER_CONSTANT, 0);
            return warped_image;
        }
        else
        {
            std::cout << "error, channels is: " << channels << std::endl;
            return cv::Mat();
        }
    }

    Bbox ImgReconstruct::get_transformed_points(Bbox &box, const cv::Mat &homography, int img_width, int img_height)
    {
        int x_center = box.x + box.w / 2;
        int y_center = box.y + box.h / 2;

        std::vector<cv::Point2f> points = {
            cv::Point2f(x_center - box.w / 2.0f, y_center - box.h / 2.0f),
            cv::Point2f(x_center + box.w / 2.0f, y_center - box.h / 2.0f),
            cv::Point2f(x_center - box.w / 2.0f, y_center + box.h / 2.0f),
            cv::Point2f(x_center + box.w / 2.0f, y_center + box.h / 2.0f)};

        std::vector<cv::Point2f> transformed_points(4);
        cv::perspectiveTransform(points, transformed_points, homography);

        float min_x = std::floor(transformed_points[0].x);
        float min_y = std::floor(transformed_points[0].y);
        float max_x = std::ceil(transformed_points[0].x);
        float max_y = std::ceil(transformed_points[0].y);

        for (const auto &point : transformed_points)
        {
            min_x = std::min(min_x, std::floor(point.x));
            min_y = std::min(min_y, std::floor(point.y));
            max_x = std::max(max_x, std::ceil(point.x));
            max_y = std::max(max_y, std::ceil(point.y));
        }

        float img_width_f = static_cast<float>(img_width);
        float img_height_f = static_cast<float>(img_height);

        if (max_x < 0.0f || max_y < 0.0f || min_x >= img_width_f || min_y >= img_height_f)
        {
            return Bbox{0, 0, 0, 0};
        }

        min_x = std::max(0.0f, min_x);
        min_y = std::max(0.0f, min_y);
        max_x = std::min(img_width_f, max_x);
        max_y = std::min(img_height_f, max_y);

        uint16_t min_x_16 = static_cast<uint16_t>(std::floor(min_x / 8.0) * 8);
        uint16_t min_y_16 = static_cast<uint16_t>(std::floor(min_y / 8.0) * 8);
        uint16_t max_x_16 = static_cast<uint16_t>(std::ceil(max_x / 8.0) * 8);
        uint16_t max_y_16 = static_cast<uint16_t>(std::ceil(max_y / 8.0) * 8);

        // 将计算得到的最小值和最大值包装成 Bbox 结构体返回
        Bbox transformed_bbox;
        transformed_bbox.x = min_x_16;
        transformed_bbox.y = min_y_16;
        transformed_bbox.w = static_cast<uint16_t>(std::max(0, max_x_16 - min_x_16));
        transformed_bbox.h = static_cast<uint16_t>(std::max(0, max_y_16 - min_y_16));

        return transformed_bbox;
    }

    std::unique_ptr<uint8_t[]> ImgReconstruct::create_buffer(const cv::Mat &image, size_t &buffer_size)
    {
        buffer_size = image.total() * image.elemSize();

        if (image.empty() || buffer_size == 0)
        {
            buffer_size = 0;
            return std::make_unique<uint8_t[]>(0);
        }

        std::unique_ptr<uint8_t[]> buffer = std::make_unique<uint8_t[]>(buffer_size);

        if (image.isContinuous())
        {
            std::memcpy(buffer.get(), image.data, buffer_size);
        }
        else
        {
            size_t row_size = image.cols * image.elemSize();
            for (int i = 0; i < image.rows; ++i)
            {
                std::memcpy(buffer.get() + i * row_size, image.ptr<uint8_t>(i), row_size);
            }
        }

        return buffer;
    }

    std::shared_ptr<DataObject> ImgReconstruct::process(const std::vector<std::shared_ptr<DataObject>> &inputs)
    {
        if (inputs.size() < 1)
        {
            return nullptr;
        }

        auto package = std::dynamic_pointer_cast<DataPackage>(inputs[0]);

        auto result = std::dynamic_pointer_cast<DataPackage>(inputs[0]);

        if (!package)
        {
            return nullptr;
        }

        // 获取H矩阵，并进行下采样
        Homography ho = package->get_homography();
        for (int i = 0; i < 9; ++i)
        {
            H_ser(i / 3, i % 3) = ho.h[i];
        }
        cv::Mat h_down = (cv::Mat_<float>(3, 3) << 0.125, 0, 0, 0, 0.125, 0, 0, 0, 1);
        cv::Mat h_up = (cv::Mat_<float>(3, 3) << 8, 0, 0, 0, 8, 0, 0, 0, 1);
        cv::Mat h_sample = h_down * H_ser * h_up;

        // 获取目标框信息
        // uint8_t obj_num = package->get_obj_num();
        std::vector<ObjectInfo> obj_info = package->get_object_info();

        std::vector<Bbox> rects;
        std::transform(obj_info.begin(), obj_info.end(), std::back_inserter(rects),
                       [](const ObjectInfo &obj)
                       { return obj.rect; });

        // 对于关键帧，直接设置关键帧图像做后续变换使用，直接返回图像
        if (package->is_keyframe())
        {
            memcpy(img_key.data, package->get_background(), 135 * 160);
            next_img_enc = img_key;
            prev_image_obj_bbox = rects;

            // 解码图像并设置
            // TODO
            void *img_buffer = allocator_->malloc(1080 * 1280);
            cudaMemcpyAsync(vqvae_inputs_["encoding_indices"].data,
                            result->get_background(),
                            shapeToNumElement(vqvae_inputs_["encoding_indices"].shape) * dataTypeToSize(vqvae_inputs_["encoding_indices"].dtype),
                            cudaMemcpyHostToDevice, stream_);

            vqvae_runner_->process();
            cudaMemcpyAsync(img_buffer,
                            vqvae_outputs_["reconstructed_image"].data,
                            shapeToNumElement(vqvae_outputs_["reconstructed_image"].shape) * dataTypeToSize(vqvae_outputs_["reconstructed_image"].dtype),
                            cudaMemcpyDeviceToHost, stream_);
            cudaStreamSynchronize(stream_);
            result->set_rgb(cv::Mat(1080, 1280, CV_8UC1, img_buffer));
            return result;
        }

        // 更新前后帧目标框信息
        // prev_image_obj_bbox = next_image_obj_bbox;
        next_image_obj_bbox = rects;

        // 合并前后帧目标框信息并进行缩放
        std::vector<Bbox> transformed_bbox;
        if (!prev_image_obj_bbox.empty())
        {
            transformed_bbox.reserve(prev_image_obj_bbox.size());
            for (auto &box : prev_image_obj_bbox)
            {
                Bbox transformed_box = get_transformed_points(box, H_ser, 1280, 1080);
                if (!(transformed_box.x == 0 && transformed_box.y == 0 && transformed_box.w == 0 && transformed_box.h == 0))
                {
                    transformed_bbox.push_back(transformed_box);
                }
            }
        }

        std::vector<Bbox> combined_bbox = transformed_bbox;
        combined_bbox.insert(combined_bbox.end(), rects.begin(), rects.end());

        // 获取前景信息流
        const uint8_t *foreground_data = package->get_foreground();
        const size_t foreground_length = package->get_foreground_length();

        // 重建图像
        cv::Mat warped_image;

        // 计算需要覆盖为纯黑区域的mask
        cv::Mat mask = cv::Mat::ones(img_key.size(), CV_8UC1) * 255;
        cv::Mat warped_mask;
        cv::warpPerspective(mask, warped_mask, h_sample, cv::Size(160, 135), cv::INTER_NEAREST, cv::BORDER_CONSTANT, cv::Scalar(0)); // 默认为单通道

        // 获取到全部框的数量不为0时，才进行缩放，同时校验所需字节数是否与前景信息流长度一致
        if (!(combined_bbox.empty()))
        {
            const int img_height = 135;
            const int img_width = 160;
            for (auto &box : combined_bbox)
            {
                box.x /= 8;
                box.y /= 8;
                box.w /= 8;
                box.h /= 8;

                if (box.x < 0)
                {
                    box.w += box.x;
                    box.x = 0;
                }
                if (box.y < 0)
                {
                    box.h += box.y;
                    box.y = 0;
                }
                if (box.x + box.w > img_width)
                {
                    box.w = img_width - box.x;
                }
                if (box.y + box.h > img_height)
                {
                    box.h = img_height - box.y;
                }

                box.w = std::max(box.w, static_cast<uint16_t>(1));
                box.h = std::max(box.h, static_cast<uint16_t>(1));
            }

            // 校验所有目标框所需字节数与前景信息流长度是否一致
            size_t required_bytes = 0;
            for (const auto &box : combined_bbox)
            {
                required_bytes += box.w * box.h;
            }

            if (required_bytes != foreground_length)
            {
                std::cout << "required bytes: " << required_bytes << ", foreground length: " << foreground_length << std::endl;
            }
        }

        if (!img_key.empty())
        {
            warped_image = warp_image(img_key, h_sample, cv::Size(160, 135), 0);
        }
        else
        {
            std::cout << "img_key is empty!" << std::endl;
            return result;
        }

        if (foreground_data && foreground_length > 0)
        {
            cv::Mat output_image = warped_image.clone();
            size_t data_offset = 0;

            if (combined_bbox.empty())
            {
                std::cout << "Error: No bounding boxes to fill" << std::endl;
            }

            for (const auto &box : combined_bbox)
            {
                if (data_offset + box.w * box.h > foreground_length)
                {
                    std::cout << "Error: Foreground data overflow at box (" << box.x << "," << box.y << ")" << std::endl;
                }

                if (box.x >= 0 && box.y >= 0 && box.x + box.w <= output_image.cols && box.y + box.h <= output_image.rows)
                {
                    cv::Rect roi(box.x, box.y, box.w, box.h);
                    warped_mask(roi).setTo(255);
                    cv::Mat roi_img = output_image(roi);

                    for (int y = 0; y < box.h; ++y)
                    {
                        for (int x = 0; x < box.w; ++x)
                        {
                            uint8_t pixel_value = foreground_data[data_offset++];
                            roi_img.at<uint8_t>(y, x) = pixel_value;
                        }
                    }
                }
            }

            // 将数据填充rgb
            // 解码图像并设置rgb图像，根据模式不同可以选择是否将填充区域设置为纯黑
            // TODO
            cv::Mat warped_mask_rgb;                                                                 // 需要设置为纯黑的区域
            cv::resize(warped_mask, warped_mask_rgb, cv::Size(1280, 1080), 0, 0, cv::INTER_NEAREST); // 直接放大

            void *img_buffer = allocator_->malloc(1080 * 1280);
            cudaMemcpyAsync(vqvae_inputs_["encoding_indices"].data,
                            (uint8_t *)output_image.data,
                            shapeToNumElement(vqvae_inputs_["encoding_indices"].shape) * dataTypeToSize(vqvae_inputs_["encoding_indices"].dtype),
                            cudaMemcpyHostToDevice, stream_);

            vqvae_runner_->process();
            cudaMemcpyAsync(img_buffer,
                            vqvae_outputs_["reconstructed_image"].data,
                            shapeToNumElement(vqvae_outputs_["reconstructed_image"].shape) * dataTypeToSize(vqvae_outputs_["reconstructed_image"].dtype),
                            cudaMemcpyDeviceToHost, stream_);
            cudaStreamSynchronize(stream_);
            result->set_rgb(cv::Mat(1080, 1280, CV_8UC1, img_buffer));
            return result;
        }
        else
        {
            // 没有前景数据则使用变换后的图像作为结果
            // 解码图像并设置rgb图像，根据模式不同可以选择是否将填充区域设置为纯黑
            // TODO
            std::cout << "foreground data is empty" << std::endl;
            cv::Mat warped_mask_copy;
            cv::resize(warped_mask, warped_mask_copy, cv::Size(1280, 1080), 0, 0, cv::INTER_NEAREST); // 直接放大

            void *img_buffer = allocator_->malloc(1080 * 1280);
            cudaMemcpyAsync(vqvae_inputs_["encoding_indices"].data,
                            (uint8_t *)warped_image.data,
                            shapeToNumElement(vqvae_inputs_["encoding_indices"].shape) * dataTypeToSize(vqvae_inputs_["encoding_indices"].dtype),
                            cudaMemcpyHostToDevice, stream_);

            vqvae_runner_->process();
            cudaMemcpyAsync(img_buffer,
                            vqvae_outputs_["reconstructed_image"].data,
                            shapeToNumElement(vqvae_outputs_["reconstructed_image"].shape) * dataTypeToSize(vqvae_outputs_["reconstructed_image"].dtype),
                            cudaMemcpyDeviceToHost, stream_);
            cudaStreamSynchronize(stream_);
            result->set_rgb(cv::Mat(1080, 1280, CV_8UC1, img_buffer));

            return result;
        }
    }
}