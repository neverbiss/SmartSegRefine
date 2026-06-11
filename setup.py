"""SmartSegRefine: VLM-Driven Iterative Segmentation Refinement."""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="smartsegrefine",
    version="1.0.0",
    author="neverbiss",
    description="VLM-driven iterative segmentation refinement combining SAM3 with vision-language models",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/neverbiss/SmartSegRefine",
    license="MIT",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "torch>=1.7",
        "torchvision>=0.8",
        "opencv-python",
        "numpy",
        "matplotlib",
        "tqdm",
        "Pillow",
        "requests",
        "openai",
    ],
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Image Recognition",
    ],
    keywords=["segmentation", "SAM3", "VLM", "mask-refinement", "iterative-refinement", "computer-vision"],
)
