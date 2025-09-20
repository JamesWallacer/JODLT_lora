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

#include "entropy_encoder.h"

namespace GryFlux
{
    std::shared_ptr<DataObject> EntropyEncoder::process(const std::vector<std::shared_ptr<DataObject>> &inputs)
    {
        if (inputs.size() < 2)
            return nullptr;

        // inputs[0]: 压缩前景结果
        // inputs[1]: 压缩背景结果
        auto ForeRes = std::dynamic_pointer_cast<DataPackage>(inputs[0]);
        auto BackRes = std::dynamic_pointer_cast<DataPackage>(inputs[1]);

        // 默认输出结果向第一个输入对齐
        auto result = std::dynamic_pointer_cast<DataPackage>(inputs[0]);

        if (!ForeRes || !BackRes)
        {
            return nullptr;
        }

        // 创建数据包
        result->encoder_stream();

        return result;
    }
}