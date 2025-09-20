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
#include "orb.h"
#include <iostream>

ORB::ORB() : CMC() {
  detector_ = cv::ORB::create(256, 1.2f, 4);
  descriptor_ = cv::ORB::create(256, 1.2f, 4);
  matcher_ = cv::DescriptorMatcher::create("BruteForce-Hamming");
}

cv::Mat ORB::apply(const cv::Mat& cur_frame, const std::vector<ObjectInfo>& objects, const float scale) {
  // cv::cvtColor(cur_frame, cur_frame, cv::COLOR_BGR2RGB);
  // cv::imwrite("cur_frame.jpg", cur_frame);

  // Step0: masking
  std::cout << "Step0: masking, cur_frame.rows=" << cur_frame.rows << ", cur_frame.cols=" << cur_frame.cols 
            << ", cur_frame.type()=" << cur_frame.type() << std::endl;

  cv::Mat mask = cv::Mat::zeros(cur_frame.rows, cur_frame.cols, CV_8U);
  int roiTop = 0.02 * mask.rows;     // 区域顶部边界
  int roiBottom = 0.98 * mask.rows;  // 区域底部边界
  int roiLeft = 0.02 * mask.cols;    // 区域左侧边界
  int roiRight = 0.98 * mask.cols;   // 区域右侧边界
  cv::Mat roi = mask(cv::Range(roiTop, roiBottom), cv::Range(roiLeft, roiRight));
  roi.setTo(255);
  for (const auto& object : objects) {
    cv::Rect_<float> scaled_tlbr;
    scaled_tlbr.x = object.rect.x * scale;
    scaled_tlbr.y = object.rect.y * scale;
    scaled_tlbr.width = object.rect.w * scale;
    scaled_tlbr.height = object.rect.h * scale;
    auto tlbr_mask = mask(scaled_tlbr);
    tlbr_mask.setTo(0);
  }
  // cv::Mat mask_frame;
  // cur_frame.copyTo(mask_frame, mask);
  // cv::imwrite("mask.jpg", mask_frame);


  // Step1. Detect keypoints
  std::cout << "Step1. Detect keypoints" << std::endl;

  detector_->detect(cur_frame, cur_keypoints_, mask);


  // Step2. Compute descriptors
  std::cout << "Step2. Compute descriptors" << std::endl;

  descriptor_->compute(cur_frame, cur_keypoints_, cur_descriptors_);


  cv::Mat H = cv::Mat::eye(2, 3, CV_32F);
  // Handle the first frame
  if (!this->initialized_) {
    std::cout << "Initialize the first frame" << std::endl;
    pre_frame_ = cur_frame.clone();
    pre_descriptors_ = cur_descriptors_.clone();
    pre_keypoints_ = cur_keypoints_;
    initialized_ = true;
  } else {
    // Step3. Match descriptors
    std::cout << "Step3. Match descriptors" << std::endl;
    std::vector<cv::DMatch> matches;
    matcher_->match(pre_descriptors_, cur_descriptors_, matches);

    // Handle empty matches case
    if (matches.size() == 0) {
      // Store to next iteration
      pre_frame_ = cur_frame.clone();
      pre_descriptors_ = cur_descriptors_.clone();
      pre_keypoints_ = cur_keypoints_;

    } else {


      // Step4. Filter good match
      std::cout << "Step4. Filter good match" << std::endl;

      double min_dist = 1000, max_dist = 0;
      for (int i = 0; i < pre_descriptors_.rows; i++) {
        double dist = matches[i].distance;
        if (dist < min_dist) min_dist = dist;
        if (dist > max_dist) max_dist = dist;
      }

      std::vector<cv::Point2f> cur_pts;
      std::vector<cv::Point2f> pre_pts;
      for (int i = 0; i < pre_descriptors_.rows; i++) {
        if (matches[i].distance <= std::max(2 * min_dist, 30.0)) {
          int pre_idx = matches[i].queryIdx;
          int cur_idx = matches[i].trainIdx;
          std::cout << "cur_idx=" << cur_idx << ", pre_idx=" << pre_idx 
                    << ", cur_keypoints_.size()=" << cur_keypoints_.size() 
                    << ", pre_keypoints_.size()=" << pre_keypoints_.size() << std::endl;
          cur_pts.emplace_back(cur_keypoints_[cur_idx].pt);
          pre_pts.emplace_back(pre_keypoints_[pre_idx].pt);
        }
      }


      // Step5. Find rigid matrix
      std::cout << "Step5. Find rigid matrix" << std::endl;

      if (pre_pts.size() > 4 && pre_pts.size() == cur_pts.size()) {
        auto d_H = cv::estimateAffinePartial2D(pre_pts, cur_pts);
        d_H.convertTo(H, CV_32F);
        // Handle scale
        H.at<float>(0, 2) /= scale;
        H.at<float>(1, 2) /= scale;
      } else {
        std::cerr << "Not enough matching points" << std::endl;
      }


      // Store to next iteration
      pre_frame_ = cur_frame.clone();
      pre_descriptors_ = cur_descriptors_.clone();
      pre_keypoints_ = cur_keypoints_;
    }
  }

  // std::cout << "=================ORB Start Profiling=================" << std::endl;
  // // profiling each stage
  // for (int i = 0; i < profiles.size(); ++i) {
  //   double t = profiles[i].get_profile();
  //   std::cout << "Stage " << (i + 1) << ": latency " << t << " ms" << std::endl;
  // }
  // std::cout << "==================ORB End Profiling==================" << std::endl;
  return H;
}
