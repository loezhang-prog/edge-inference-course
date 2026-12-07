# 端侧推理学习项目

从 llama.cpp 的 CPU 推理开始，逐步完成 Android ARM64 部署、SIMD 算子练习和 ggml 性能对照。

- [16 周社招学习计划](端侧推理社招学习计划.md)
- [第 1～14 周逐周代码和运行命令](edge-course/README.md)
- [独立 C++ 算子练习](i8-dot/CMakeLists.txt)
- [llama.cpp 官方源码](third_party/llama.cpp)

## 获取依赖

从 GitHub 克隆后，在仓库根目录同步 llama.cpp 子模块。模型文件按实验需要单独下载。

~~~bash
git -c core.longpaths=true submodule update --init --recursive
~~~

在 Ubuntu 或 WSL2 运行第一周基线。脚本把模型、编译产物和实验结果放在仓库的 .local/baseline/。

~~~bash
bash run-llama-cpu-lab.sh
~~~

## 推送到 GitHub

在 GitHub 创建一个空仓库，然后在本目录执行。将 URL 换成自己的仓库地址。如果 Git 提示缺少作者信息，请配置自己的 Git 用户名和邮箱。

~~~bash
git add -A
git commit -m "Add edge inference learning project"
git remote add origin https://github.com/USERNAME/edge-inference-course.git
git push -u origin main
~~~

其他人可以通过 Git 下载项目和依赖。

~~~bash
git -c core.longpaths=true clone --recurse-submodules https://github.com/USERNAME/edge-inference-course.git
~~~
