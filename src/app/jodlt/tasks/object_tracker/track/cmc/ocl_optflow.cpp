/*************************************************************************************************************************
 * Copyright 2023 Xidian114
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
#include "ocl_optflow.h"
#include <iostream>

OclOptflow::OclOptflow() : CMC() {
  cv::ocl::setUseOpenCL(true);
  if (!cv::ocl::haveOpenCL()) {
    std::cerr << "OpenCL is not available." << std::endl;
    throw std::runtime_error("OpenCL is not available.");
  }
  if (!context_.create(cv::ocl::Device::TYPE_GPU)) {
    std::cerr << "Failed creating the context." << std::endl;
    throw std::runtime_error("Failed creating the context.");
  }
  int devices_num = context_.ndevices();
  std::cout << devices_num << " gpu devices are detected." << std::endl;
  for (int i = 0; i < devices_num; i++) {
    device_ = context_.device(i);
    std::cout << "name:              " << device_.name() << std::endl;
    std::cout << "aviable:           " << device_.available() << std::endl;
    std::cout << "imageSupport:      " << device_.imageSupport() << std::endl;
    std::cout << "OpenCL_C_Version:  " << device_.OpenCL_C_Version() << std::endl;
  }
}

OclOptflow::~OclOptflow() {
}

cv::Mat OclOptflow::apply(const cv::Mat& cur_frame, const std::vector<ObjectInfo>& objects, const float scale) {

  std::cout << "Step0. Convert to gray image" << std::endl;
  cur_frame_ = cur_frame.getUMat(cv::ACCESS_READ);
  std::cout << "Step1. Detect keypoints" << std::endl;
  cv::goodFeaturesToTrack(cur_frame_, cur_points_, 1000, 0.01, 1, cv::UMat(), 3, false, 0.04);


  cv::Mat H = cv::Mat::eye(2, 3, CV_32F);
  // Handle the first frame
  if (!this->initialized_) {
    std::cout << "Initialize the first frame" << std::endl;
    pre_frame_ = cur_frame_;
    pre_points_ = cur_points_;
    initialized_ = true;
  } else {
    // Step2. Find correspondences
    std::cout << "Step2. Find correspondences" << std::endl;
    std::vector<uchar> status;
    std::vector<float> err;
    std::vector<cv::Point2f> matched_keypoints;
    calcOpticalFlowPyrLK(pre_frame_, cur_frame_, pre_points_, matched_keypoints, status, err);

    // Step3. Filter good match
    // std::cout << "Step3. Filter good match" << std::endl;
    // std::vector<cv::Point2f> pre_points, cur_points;
    // for (int i = 0; i < status.size(); ++i) {
    //   if (status[i]) {
    //     pre_points.emplace_back(pre_points_[i]);
    //     cur_points.emplace_back(matched_keypoints[i]);
    //   }
    // }

    // Step4. Find rigid matrix
    std::cout << "Step4. Find rigid matrix" << std::endl;
    if (pre_points_.size() > 4 && pre_points_.size() == matched_keypoints.size()) {
      auto d_H = cv::estimateAffinePartial2D(pre_points_, matched_keypoints);
      d_H.convertTo(H, CV_32F);
      // Handle scale
      H.at<float>(0, 2) /= scale;
      H.at<float>(1, 2) /= scale;
    } else {
      std::cerr << "Not enough matching points" << std::endl;
    }

    // Store to next iteration
    pre_frame_ = cur_frame_;
    pre_points_ = cur_points_;
  }
  return H;
}
