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
#include "gtest/gtest.h"
#include "common/package.h"
#include <opencv2/opencv.hpp>
#include <vector>
#include <cstring>
#include <random>

#define ALIGN_BITS 3
#define ALIGN_NUM (1 << ALIGN_BITS)

bool isMultiple(int number)
{
    // 处理除数为0的情况
    if (ALIGN_NUM == 0)
    {
        return false;
    }

    return (number % ALIGN_NUM) == 0;
}

TEST(DataPackageTest, TimestampTest)
{
    DataPackage pkg;
    uint64_t ts = 123456789;
    pkg.set_timestamp(ts);
    EXPECT_EQ(pkg.get_timestamp(), ts);
}

TEST(DataPackageTest, CameraInfoTest)
{
    DataPackage pkg;
    double cm[6] = {1.1, 2.2, 3.3, 4.4, 5.5, 6.6};
    pkg.set_camera_info(5, 1, cm);
    EXPECT_EQ(pkg.get_uav_id(), 5);
    EXPECT_EQ(pkg.get_camera_type(), 1);
    CameraMatrix retCm = pkg.get_camera_matrix();
    // 简单校验第一个值
    EXPECT_DOUBLE_EQ(retCm.member.x, 1.1);
}

TEST(DataPackageTest, LaserDistanceTest)
{
    DataPackage pkg;
    float ld = 123.456;
    pkg.set_laser_distance(ld);
    EXPECT_FLOAT_EQ(pkg.get_laser_distance(), ld);
}

TEST(DataPackageTest, ObjectInfoTest)
{
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<uint16_t> dist_w(0, 1280);
    std::uniform_int_distribution<uint16_t> dist_h(0, 1080);

    DataPackage pkg;
    uint8_t obj_num = 2;
    std::vector<ObjectInfo> objs_ori;
    for (int i = 0; i < obj_num; i++)
    {
        ObjectInfo obj;
        obj.uid = i;
        obj.tracker_id = i;
        obj.rect.x = dist_w(gen);
        obj.rect.y = dist_h(gen);
        obj.rect.w = dist_w(gen);
        obj.rect.h = dist_h(gen);
        obj.prob = 0.8;
        obj.label = i % 3;
        obj.wgs84[0] = 0.0;
        obj.wgs84[1] = 0.0;
        obj.wgs84[2] = 0.0;
        pkg.push_object_info(obj);
        // 向下对齐到8的倍数
        obj.rect.x = obj.rect.x / ALIGN_NUM * ALIGN_NUM;
        obj.rect.y = obj.rect.y / ALIGN_NUM * ALIGN_NUM;
        // 向上对齐到8的倍数
        obj.rect.w = (obj.rect.w + ALIGN_NUM - 1) / ALIGN_NUM * ALIGN_NUM;
        obj.rect.h = (obj.rect.h + ALIGN_NUM - 1) / ALIGN_NUM * ALIGN_NUM;
        objs_ori.push_back(obj);
    }
    pkg.set_obj_num(obj_num);
    std::vector<ObjectInfo> objs = pkg.get_object_info();
    EXPECT_EQ(objs.size(), obj_num);
    for (auto i = 0; i < obj_num; i++)
    {
        EXPECT_EQ(objs[i].tracker_id, objs_ori[i].tracker_id);
        EXPECT_EQ(objs[i].rect.x, objs_ori[i].rect.x);
        EXPECT_EQ(objs[i].rect.y, objs_ori[i].rect.y);
        EXPECT_EQ(objs[i].rect.h, objs_ori[i].rect.h);
        EXPECT_EQ(objs[i].rect.w, objs_ori[i].rect.w);
        EXPECT_EQ(objs[i].label, objs_ori[i].label);
        // 校验是否对齐
        EXPECT_TRUE(isMultiple(objs[i].rect.x));
        EXPECT_TRUE(isMultiple(objs[i].rect.y));
        EXPECT_TRUE(isMultiple(objs[i].rect.w));
        EXPECT_TRUE(isMultiple(objs[i].rect.h));
    }
}

TEST(DataPackageTest, HomographyTest)
{
    DataPackage pkg;
    float h[9] = {1.0f, 0, 0, 0, 1.0f, 0, 0, 0, 1.0f};
    pkg.set_homography(h);
    Homography retH = pkg.get_homography();
    EXPECT_FLOAT_EQ(retH.h[0], 1.0f);
    EXPECT_FLOAT_EQ(retH.h[4], 1.0f);
    EXPECT_FLOAT_EQ(retH.h[8], 1.0f);
}

TEST(DataPackageTest, KeyframeTest)
{
    DataPackage pkg;
    pkg.set_keyframe(true);
    EXPECT_TRUE(pkg.is_keyframe());
    pkg.set_keyframe(false);
    EXPECT_FALSE(pkg.is_keyframe());
}

TEST(DataPackageTest, ImageTest)
{
    DataPackage pkg;
    cv::Mat dummy = cv::Mat::zeros(480, 640, CV_8UC1);
    pkg.set_rgb(dummy);
    pkg.set_ir(dummy);
    pkg.set_lowlight(dummy);
    auto rgb = pkg.get_rgb();
    auto ir = pkg.get_ir();
    auto lowlight = pkg.get_lowlight();
    EXPECT_FALSE(rgb.empty());
    EXPECT_FALSE(ir.empty());
    EXPECT_FALSE(lowlight.empty());
}

TEST(DataPackageTest, ForegroundBackgroundTest)
{
    DataPackage pkg;
    uint8_t dummyBuf[10] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    pkg.set_foreground(dummyBuf, 10);
    pkg.set_background(dummyBuf, 10);
    EXPECT_EQ(pkg.get_foreground_length(), 10);
    EXPECT_EQ(pkg.get_background_length(), 10);
    // 可增加对数据本身的简单验证
    EXPECT_EQ(pkg.get_foreground()[0], 0);
    EXPECT_EQ(pkg.get_background()[9], 9);
}

TEST(DataPackageTest, EncoderParseStreamTest)
{
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<uint16_t> dist_w(0, 1280);
    std::uniform_int_distribution<uint16_t> dist_h(0, 1080);
    std::uniform_real_distribution<float> dist_ld(0.0, 1000.0);

    // 设置初始数据
    DataPackage pkg;
    uint64_t ts = 987654321;
    pkg.set_timestamp(ts);
    double cm[6] = {7.7, 8.8, 9.9, 10.10, 11.11, 12.12};
    pkg.set_camera_info(3, 2, cm);
    float h[9] = {0.9f, 0.8f, 0.7f, 0.6f, 0.5f, 0.4f, 0.3f, 0.2f, 0.1f};
    pkg.set_homography(h);
    pkg.set_obj_num(1);
    float ld = dist_ld(gen);
    pkg.set_laser_distance(ld);
    ObjectInfo obj;
    obj.uid = 0;
    obj.tracker_id = 0;
    obj.rect.x = dist_w(gen);
    obj.rect.y = dist_h(gen);
    obj.rect.w = dist_w(gen);
    obj.rect.h = dist_h(gen);
    obj.prob = 0.8;
    obj.label = 0 % 3;
    obj.wgs84[0] = 0.0;
    obj.wgs84[1] = 0.0;
    obj.wgs84[2] = 0.0;
    pkg.push_object_info(obj);
    // 向下对齐到8的倍数
    obj.rect.x = obj.rect.x / ALIGN_NUM * ALIGN_NUM;
    obj.rect.y = obj.rect.y / ALIGN_NUM * ALIGN_NUM;
    // 向上对齐到8的倍数
    obj.rect.w = (obj.rect.w + ALIGN_NUM - 1) / ALIGN_NUM * ALIGN_NUM;
    obj.rect.h = (obj.rect.h + ALIGN_NUM - 1) / ALIGN_NUM * ALIGN_NUM;

    pkg.set_keyframe(true);
    uint8_t dummyBuf[5] = {5, 4, 3, 2, 1};
    pkg.set_foreground(dummyBuf, 5);
    pkg.set_background(dummyBuf, 5);
    cv::Mat dummy = cv::Mat::zeros(480, 640, CV_8UC1);
    pkg.set_rgb(dummy);
    pkg.set_ir(dummy);
    pkg.set_lowlight(dummy);

    // 编码包
    pkg.encoder_stream();
    const uint8_t *stream = pkg.get_stream();
    size_t len = pkg.get_stream_length();

    // 新包解析该流
    DataPackage pkg2;
    // 为解析流需要拷贝数据
    uint8_t *newStream = new uint8_t[len];
    std::memcpy(newStream, stream, len);
    pkg2.set_stream(newStream, len);
    pkg2.parse_stream();
    delete[] newStream;

    EXPECT_EQ(pkg2.get_timestamp(), ts);
    EXPECT_EQ(pkg2.get_uav_id(), 3);
    EXPECT_EQ(pkg2.get_camera_type(), 2);
    Homography retH = pkg2.get_homography();
    EXPECT_FLOAT_EQ(retH.h[0], 0.9f);
    EXPECT_LE(std::abs(ld - pkg2.get_laser_distance()), 0.0078);
    std::vector<ObjectInfo> objs = pkg2.get_object_info();
    EXPECT_EQ(objs.size(), 1);
    EXPECT_EQ(objs[0].tracker_id, obj.tracker_id);
    EXPECT_EQ(objs[0].rect.x, obj.rect.x);
    EXPECT_EQ(objs[0].rect.y, obj.rect.y);
    EXPECT_EQ(objs[0].rect.h, obj.rect.h);
    EXPECT_EQ(objs[0].rect.w, obj.rect.w);
    EXPECT_EQ(objs[0].label, obj.label);

    // 校验是否对齐
    EXPECT_TRUE(isMultiple(objs[0].rect.x));
    EXPECT_TRUE(isMultiple(objs[0].rect.y));
    EXPECT_TRUE(isMultiple(objs[0].rect.w));
    EXPECT_TRUE(isMultiple(objs[0].rect.h));

    // 注意：背景长度在 parse_stream 中取自编码包
    EXPECT_EQ(pkg2.get_background_length(), pkg.get_background_length());
}

int main(int argc, char **argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
