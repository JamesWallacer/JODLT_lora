function(detect_installed_gpus)
  set(cufile ${PROJECT_BINARY_DIR}/detect_cuda_archs.cu)
  file(WRITE ${cufile} ""
    "#include \"stdio.h\"\n"
    "#include \"cuda.h\"\n"
    "#include \"cuda_runtime.h\"\n"
    "int main() {\n"
    "  int count = 0;\n"
    "  if (cudaSuccess != cudaGetDeviceCount(&count)) return -1;\n"
    "  if (count == 0) return -1;\n"
    "  for (int device = 0; device < count; ++device) {\n"
    "    cudaDeviceProp prop;\n"
    "    if (cudaSuccess == cudaGetDeviceProperties(&prop, device))\n"
    "      printf(\"%d.%d \", prop.major, prop.minor);\n"
    "  }\n"
    "  return 0;\n"
    "}\n")
  execute_process(COMMAND "${CMAKE_CUDA_COMPILER}"
    "--run" "${cufile}"
    WORKING_DIRECTORY "${PROJECT_BINARY_DIR}/CMakeFiles/"
    RESULT_VARIABLE nvcc_res OUTPUT_VARIABLE nvcc_out
    ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE)

  if(nvcc_res EQUAL 0)
    # Only use last item of nvcc_out (the last device's compute capability).
    string(REGEX REPLACE "\\." "" nvcc_out "${nvcc_out}")
    string(REGEX MATCHALL "[0-9()]+" nvcc_out "${nvcc_out}")
    list(GET nvcc_out -1 nvcc_out)
    set(CUDA_gpu_detect_output ${nvcc_out} CACHE INTERNAL "Returned GPU architetures from detect_installed_gpus tool" FORCE)
  endif()

  if(NOT CUDA_gpu_detect_output)
    message(WARNING "Automatic GPU detection failed. And SM is not specified, Building for all known architectures.")
    message(WARNING "Assign GPU architecture (sm=70,75,80,86,87,90)")
    set(SM_LIST 70 75 80 86 87 90)

    # 遍历 SM 变量列表
    foreach(ARCH ${SM_LIST})
      # 生成对应的 CUDA 架构编译选项，并添加到 CUDA_ARCH_FLAGS 字符串
      set(ARCHS "${ARCHS} -gencode=arch=compute_${ARCH},code=\\\"sm_${ARCH},compute_${ARCH}\\\"")
    endforeach()
    
        set(CUDA_ARCH_FLAGS "${ARCHS}" PARENT_SCOPE)
    set(USING_WMMA True PARENT_SCOPE)
  else()
    set(SM ${CUDA_gpu_detect_output})
    message(STATUS "Automatic GPU detection successed. SM=${SM}")
    set(CMAKE_CUDA_ARCHITECTURES ${SM} PARENT_SCOPE)
    message(STATUS "Setting detected CUDA architecture: ${SM}")
    set(CUDA_ARCH_FLAGS "-gencode=arch=compute_${SM},code=\\\"sm_${SM},compute_${SM}\\\"" PARENT_SCOPE)
  endif()
endfunction()