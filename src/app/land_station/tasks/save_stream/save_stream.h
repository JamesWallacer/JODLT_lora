/*************************************************************************************************************************
 * Copyright 2025 fcc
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

#include <fstream>
#include <iostream>
#include <sstream>
#include <chrono>
#include <iomanip>
#include "framework/processing_task.h"
#include "common/package.h"
#include "utils/logger.h"
#include "utils/tools.h"

namespace GryFlux
{
    class SaveStream : public ProcessingTask
    {
    public:
        SaveStream(const std::string &filename, bool enable_save) : filename_(filename), enable_save_(enable_save)
        {
            if (enable_save_)
            {
                check_path(filename_);
                output_file_.open(filename_, std::ios::binary | std::ios::app);
                if (!output_file_.is_open())
                {
                    LOG.error("Failed to open file: %s", filename_.c_str());
                }
            }
        };
        ~SaveStream()
        {
            if (output_file_.is_open())
            {
                output_file_.close();
            }
        };

        std::shared_ptr<DataObject> process(const std::vector<std::shared_ptr<DataObject>> &inputs) override;

    private:
        // 输出文件流
        std::ofstream output_file_;
        std::string filename_;
        bool enable_save_ = false;
    };
}
