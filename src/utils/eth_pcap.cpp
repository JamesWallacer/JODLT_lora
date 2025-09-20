/*************************************************************************************************************************
 * Copyright 2024 Grifcc
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 *of this software and associated documentation files (the “Software”), to deal
 *in the Software without restriction, including without limitation the rights
 *to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 *copies of the Software, and to permit persons to whom the Software is
 *furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 *all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 *IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 *FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 *AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 *LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 *OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 *SOFTWARE.
 *************************************************************************************************************************/
#include "utils/eth_pcap.h"
#include "utils/logger.h"
#include "utils/thread_priority.h"

EthPcapture::EthPcapture(const std::string &eth_name, int cpu_id) : eth_(eth_name), cpu_id_(cpu_id) {}
EthPcapture::~EthPcapture()
{
  pcapClose();
}
void EthPcapture::pcapInit()
{
  if (ethHandle_ != NULL)
  {
    resetPcapEthHandle();
  }
}
void EthPcapture::pcapClose()
{
  if (ethHandle_)
  {
    pcap_breakloop(ethHandle_);
  }
}
bool EthPcapture::openCapture(const char *filter_exp, uint8_t *custom_param)
{
  set_cpu_id(eth_.c_str());
  SetThreadPriorityToMaxLevel();
  // SetProcessPriorityToMaxLevel();
  char errbuf[PCAP_ERRBUF_SIZE]; // errors buffer
  struct bpf_program fp;         // BPF filter
  if (packet_handler_ == nullptr)
  {
    LOG.error("[EthPcapture] Not set : process handler%s", errbuf);
    return false;
  }
  // open device
  ethHandle_ = pcap_open_live(eth_.c_str(), MTU_SIZE, 0, 10, errbuf);
  if (ethHandle_ == NULL)
  {
    LOG.error("[EthPcapture] can't open Ethernet(%s): %s", eth_.c_str(), errbuf);
    return false;
  }
  // compile and set filter rules
  if (pcap_compile(ethHandle_, &fp, filter_exp, 0, PCAP_NETMASK_UNKNOWN) ==
      -1)
  {
    LOG.error("[EthPcapture] can't compile filter rules: %s", pcap_geterr(ethHandle_));
    return false;
  }
  if (pcap_setfilter(ethHandle_, &fp) == -1)
  {
    LOG.error("[EthPcapture] can't set filter rules: %s", pcap_geterr(ethHandle_));
    return false;
  }
  // start capture
  pcap_loop(ethHandle_, 0, packet_handler_, custom_param);
  return true;
}
