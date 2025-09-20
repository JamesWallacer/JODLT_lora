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
#include <opencv2/opencv.hpp>
#include <cmath>
#include <iostream>

namespace GryFlux
{
class ForegroundExtractor : public ProcessingTask
{
private:
    const int code_width_;
    const int code_height_;
    const int downsample_ratio_;
    const bool is_key_frame_mode_;

    std::vector<Bbox> prev_image_obj_bbox_;
    std::vector<Bbox> next_image_obj_bbox_;

    std::unique_ptr<uint8_t[]> create_buffer_from_bbox(const void *img_buffer, std::vector<Bbox> &bbox_list, size_t &buffer_size);

    Bbox get_transformed_points(Bbox &box, const cv::Mat &homography, int img_width, int img_height);

public:
    ForegroundExtractor(const int img_width, const int img_height, const int downsample_ratio, const bool &is_key_frame_mode) : code_width_(img_width / downsample_ratio),
                                                                                                                                code_height_(img_height / downsample_ratio),
                                                                                                                                downsample_ratio_(downsample_ratio),
                                                                                                                                is_key_frame_mode_(is_key_frame_mode) {};
    std::shared_ptr<DataObject> process(const std::vector<std::shared_ptr<DataObject>> &inputs) override;
};
}
