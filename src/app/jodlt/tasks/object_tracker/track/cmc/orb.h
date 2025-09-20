/*************************************************************************************************************************
 * Copyright 2023 Xidian114
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
 * documentation files (the “Software”), to deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
 * WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
 * COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
 * OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 *************************************************************************************************************************/
#pragma once

#include "cmc.h"


/// @brief ORB-based Camera Motion Compensation
class ORB : public CMC {
 public:
  explicit ORB();
  ~ORB() override {}

  /// @brief
  /// @param cur_frame
  /// @return warpMatrix
  cv::Mat apply(const cv::Mat& cur_frame, const std::vector<ObjectInfo>& objects, const float scale) override;

 protected:
 cv::Ptr<cv::FeatureDetector> detector_; 
 cv::Ptr<cv::DescriptorExtractor> descriptor_; 
 cv::Ptr<cv::DescriptorMatcher> matcher_;
 std::vector<cv::KeyPoint> cur_keypoints_;
 std::vector<cv::KeyPoint> pre_keypoints_;
 cv::Mat cur_descriptors_;
 cv::Mat pre_descriptors_;
 cv::Mat pre_frame_;
};
