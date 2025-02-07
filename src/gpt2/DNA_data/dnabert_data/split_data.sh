#!/bin/bash

mkdir parts

split -d -l 2698986 train_shuffled.txt parts/train_ --additional-suffix .txt