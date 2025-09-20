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
#pragma once
#include <pcap/pcap.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <iostream>
#include "utils/logger.h"

#ifndef MTU_SIZE
#define MTU_SIZE 1514
#endif
typedef void PcapHandler(unsigned char *param, const struct pcap_pkthdr *header,
                         const unsigned char *pkt_data);

class EthPcapture
{
public:
  EthPcapture(const std::string &eth, int cpu_id);
  ~EthPcapture();

  void pcapInit();

  void pcapSetHandler(PcapHandler *packet_handler)
  {
    packet_handler_ = packet_handler;
  }
  void resetPcapEthHandle() { pcapClose(); }
  void pcapClose();

  pcap_t *getEthHandle() { return ethHandle_; }

  bool openCapture(const char *filter_exp, uint8_t *custom_param);

private:
  const std::string eth_;
  int cpu_id_;
  pcap_t *volatile ethHandle_ = NULL;
  PcapHandler *packet_handler_ = nullptr;
  inline void set_cpu_id(const char *process_name)
  {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(cpu_id_, &mask);
    if (pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask) < 0)
      LOG.error("[EthPcapture] Set thread affinity failed");
    LOG.debug("[EthPcapture] Bind %s process to CPU %d", process_name, cpu_id_);
  }
};
