#pragma once
#include <opencv2/opencv.hpp>
#include "common/package.h"

class CMC {
    public:
     explicit CMC() : initialized_(false) {}
     virtual ~CMC(){};
   
     /// @brief
     /// @param cur_frame
     /// @return warpMatrix
     virtual cv::Mat apply(const cv::Mat& cur_frame, const std::vector<ObjectInfo>& objects, const float scale) = 0;
   
    protected:
     bool initialized_;
   };
   