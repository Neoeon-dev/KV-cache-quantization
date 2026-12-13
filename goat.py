import subprocess, time

while True:
    result = subprocess.run(["kaggle", "kernels", "status", "navaneethv9/kv-cache-gpu-smoke"], capture_output=True, text=True)
    if "navaneethv9/kv-cache-gpu-smoke has status \"KernelWorkerStatus.QUEUED\"" not in result.stdout:
        print("Kernel is running. Exiting the script.")
        print(result.stdout)
        break
    time.sleep(5)  # Wait for 5 seconds before restarting the script

from plyer import notification

# Run your benchmark here.

notification.notify(
    title="KV cache benchmark",
    message="Our script is running in kaggle kernel. Please check the kernel for results.",
    app_name="Python",
    timeout=5,
)