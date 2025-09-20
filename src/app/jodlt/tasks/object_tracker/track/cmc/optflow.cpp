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
#include "optflow.h"
#include <iostream>

Optflow::Optflow() : CMC() {}

cv::Mat Optflow::apply(const cv::Mat& cur_frame, const std::vector<ObjectInfo>& objects, const float scale) {
  // cv::cvtColor(cur_frame, cur_frame, cv::COLOR_BGR2RGB);
  // cv::imwrite("cur_frame.jpg", cur_frame);

  // Step0. Convert to gray image

  // Step1. Detect keypoints
  std::cout << "Step1. Detect keypoints" << std::endl;

  cv::goodFeaturesToTrack(cur_frame, cur_points_, 1000, 0.01, 1, cv::Mat(), 3, false, 0.04);


  cv::Mat H = cv::Mat::eye(2, 3, CV_32F);
  // Handle the first frame
  if (!this->initialized_) {
    std::cout << "Initialize the first frame" << std::endl;
    pre_frame_ = cur_frame.clone();
    pre_points_ = cur_points_;
    initialized_ = true;
  } else {
    // Step2. Find correspondences
    std::cout << "Step2. Find correspondences" << std::endl;

    std::vector<uchar> status;
    std::vector<float> err;
    std::vector<cv::Point2f> matched_keypoints;
    calcOpticalFlowPyrLK(pre_frame_, cur_frame, pre_points_, matched_keypoints, status, err);

    // Step3. Filter good match
    std::cout << "Step3. Filter good match" << std::endl;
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
    pre_frame_ = cur_frame.clone();
    pre_points_ = cur_points_;
  }

  // std::cout << "=================Optflow Start Profiling=================" << std::endl;
  // // profiling each stage
  // for (int i = 0; i < profiles.size(); ++i) {
  //   double t = profiles[i].get_profile();
  //   std::cout << "Stage " << (i + 1) << ": latency " << t << " ms" << std::endl;
  // }
  // std::cout << "==================Optflow End Profiling==================" << std::endl;
  return H;
}
