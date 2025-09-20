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
#include <iostream>
#include <string>
#include <thread>
#include <chrono>
#include <atomic>
#include <memory>
#include <opencv2/opencv.hpp>
#include <filesystem>
#include <functional>
#include <unordered_map>

#include "framework/streaming_pipeline.h"
#include "framework/data_object.h"
#include "framework/processing_task.h"

#include "common/package.h"
#include "utils/logger.h"

#include "sink/test_consumer/test_consumer.h"
#include "source/test_producer/test_producer.h"
#include "tasks/background_extractor/background_extractor.h"
#include "tasks/entropy_encoder/entropy_encoder.h"
#include "tasks/foreground_extractor/foreground_extractor.h"
#include "tasks/img_compressor/img_compressor.h"
#include "tasks/object_detector/object_detector.h"
#include "tasks/xfeat_extractor/xfeat_extractor.h"


// 计算图构建函数
void buildStreamingComputeGraph(std::shared_ptr<GryFlux::PipelineBuilder> builder,
                                std::shared_ptr<GryFlux::DataObject> input,
                                const std::string &outputId,
                                GryFlux::TaskRegistry &taskRegistry)
{
    // 输入节点
    auto inputNode = builder->addInput("input", input);

    // 使用注册表中的任务构建计算图
    auto object_detectNode = builder->addTask("objectDetection",
                                              taskRegistry.getProcessFunction("objectDetection"),
                                              {inputNode});

    auto xfeatNode = builder->addTask("xfeatExtractor",
                                      taskRegistry.getProcessFunction("xfeatExtractor"),
                                      {inputNode});

    auto compress_imgNode = builder->addTask("compressImage",
                                             taskRegistry.getProcessFunction("compressImage"),
                                             {inputNode});

    auto compress_foreNode = builder->addTask("extractForeground",
                                              taskRegistry.getProcessFunction("extractForeground"),
                                              {object_detectNode, xfeatNode, compress_imgNode});

    auto compress_backNode = builder->addTask("extractBackground",
                                              taskRegistry.getProcessFunction("extractBackground"),
                                              {xfeatNode, compress_imgNode});

    // 输出节点，使用指定的outputId
    builder->addTask(outputId,
                     taskRegistry.getProcessFunction("output"),
                     {compress_foreNode, compress_backNode});
}

void initLogger()
{
    LOG.setLevel(GryFlux::LogLevel::INFO);
    LOG.setOutputType(GryFlux::LogOutputType::BOTH);
    LOG.setAppName("StreamingExample");
    //  如果logs目录不存在，创建logs目录
    std::filesystem::path dirPath("./logs");
    if (!std::filesystem::exists(dirPath))
    {
        try
        {
            std::filesystem::create_directories(dirPath);
        }
        catch (const std::exception &e)
        {
            LOG.error("无法创建日志目录: %s", e.what());
        }
    }
    LOG.setLogFileRoot("./logs");
}

int main(int argc, char **argv)
{
    initLogger();

    // 创建全局任务注册表
    GryFlux::TaskRegistry taskRegistry;

    // 注册各种处理任务
    taskRegistry.registerTask<GryFlux::ObjectDetector>("objectDetection");
    taskRegistry.registerTask<GryFlux::XfeatExtractor>("xfeatExtractor");
    taskRegistry.registerTask<GryFlux::ImageCompressor>("compressImage");
    taskRegistry.registerTask<GryFlux::ForegroundExtractor>("extractForeground");
    taskRegistry.registerTask<GryFlux::BackgroundExtractor>("extractBackground");
    taskRegistry.registerTask<GryFlux::EntropyEncoder>("output");

    // 创建流式处理管道
    GryFlux::StreamingPipeline pipeline(10); // 使用10个线程

    // 启用性能分析
    pipeline.enableProfiling(true);

    // 设置输出节点ID
    pipeline.setOutputNodeId("output");

    // 设置处理函数
    pipeline.setProcessor([&taskRegistry](std::shared_ptr<GryFlux::PipelineBuilder> builder,
                                          std::shared_ptr<GryFlux::DataObject> input,
                                          const std::string &outputId)
                          {
        // 调用命名函数
        buildStreamingComputeGraph(builder, input, outputId, taskRegistry); });

    // 启动管道
    pipeline.start();

    // 创建控制标志，表示是否仍在运行
    std::atomic<bool> running(true);

    // 创建输入生产者和消费者
    GryFlux::TestImageProducer producer(pipeline, running);
    GryFlux::TestConsumer consumer(pipeline, running);

    // 启动生产者和消费者
    producer.start();
    consumer.start();

    // 等待生产者和消费者线程结束
    producer.join();
    LOG.info("[main] Producer finished");

    consumer.join();
    LOG.info("[main] Consumer finished, processed %d frames", consumer.getProcessedFrames());

    pipeline.stop();
    LOG.info("[main] Pipeline stopped");
    return 0;
}