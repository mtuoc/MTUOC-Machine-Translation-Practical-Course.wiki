If you are tired of the "it works on my machine" excuse, Docker is the solution you have been looking for. This guide will walk you through the core concepts and help you run your first containerized application.

## 1. Introduction: what is Docker?

To truly understand Docker, we need to compare it with the traditional way of isolating environments: Virtual Machines (VMs). While both allow you to run isolated instances of software, they do so at very different layers of your hardware.

**Virtual Machines: The "Heavyweight" Approach**

A Virtual Machine is an emulation of a physical computer. It runs on top of a Hypervisor (software like VMware or VirtualBox) that carves out a portion of your hardware—CPU, RAM, and Disk—to create a completely independent environment. The most important thing to note is that every VM includes its own full Guest Operating System. If you want to run a tiny Python script in a VM, you have to load several gigabytes of Windows or Linux just to support it. This leads to:

* **High overhead:** Significant memory and CPU consumption.
* **Slow boot times:** You have to wait for the entire OS to start.

**Docker Containers: The "Lightweight" Alternative**

Docker takes a different approach called OS-level virtualization. Instead of virtualizing the hardware, Docker virtualizes the Operating System itself. Containers run as isolated processes on the host machine but share the host's Linux kernel. They only package the application and the specific libraries needed to run it. They don't need a guest OS.

| Feature | Virtual Machines (VMs) | Docker Containers |
| :--- | :--- | :--- |
| **Operating System** | Each VM has its own full Guest OS. | All containers share the Host OS kernel. |
| **Size** | Large (usually several GBs). | Very small (often just a few MBs). |
| **Startup Time** | Minutes (needs to boot the OS). | Seconds (starts like a normal app). |
| **Isolation** | Fully isolated (more secure by default). | Process-level isolation (very secure, but shares kernel). |
| **Efficiency** | High resource consumption. | Highly efficient; you can run dozens on one PC. |


## 2. Installation: Setting Up Your Environment

Before we proceed, it is important to note that if you are working on a shared server (for example, a university cluster or a company staging environment), Docker is most likely already installed and configured by the system administrator. You should check this by typing `docker --version` in your terminal.

However, if you wish to run Docker on your own local machine, follow the instructions below based on your hardware requirements.

### 2.a. Standard Installation (CPU-only)

This is the go-to option for general web development and standard applications.

**Windows & macOS:**

The easiest way is to download Docker Desktop. Go to the [official Docker website](https://www.docker.com/products/docker-desktop/). Download the installer and follow the wizard.

Note for Windows users: Ensure that WSL 2 (Windows Subsystem for Linux) is enabled, as it provides significantly better performance than the old Hyper-V backend.

**Linux (Ubuntu/Debian):** 

You should install Docker using the official repository to ensure you get the latest version.

```
sudo apt-get update
sudo apt-get install docker.io
sudo systemctl start docker
sudo systemctl enable docker
```

### 2.b. Advanced Installation (With GPU Support)

If you are planning to work on Machine Learning, Deep Learning, or Heavy Graphics Processing, simply having Docker is not enough. You need to allow the container to "talk" to your NVIDIA graphics card.

Requirements:

* A physical NVIDIA GPU.
* The latest NVIDIA Drivers installed on your host machine.

**Steps for Linux:**

To enable GPU support, you need to install the NVIDIA Container Toolkit. This acts as a bridge between Docker and your GPU drivers.

1. Configure the production repository:

`curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg`

2. Install the toolkit:

`sudo apt-get install -y nvidia-container-toolkit`

3. Restart the Docker daemon to apply changes:

`sudo systemctl restart docker`

** How to verify the GPU installation:** 

Run the following command. If everything is set up correctly, you should see a table showing your GPU statistics:

`docker run --rm --gpus all nvidia/cuda:12.0-base nvidia-smi`

Important: While Docker Desktop for Windows now supports GPU acceleration automatically through WSL2, Linux users must manually install the toolkit mentioned above to gain hardware access.

