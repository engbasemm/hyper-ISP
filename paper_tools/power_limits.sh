#!/bin/bash
# Thermal safety limits for training on this machine (applied at boot by power-limits.service).
# PL1 125 W (long term), PL2 200 W (short term), turbo off.
set -u
RAPL=/sys/class/powercap/intel-rapl:0
echo 1         > /sys/devices/system/cpu/intel_pstate/no_turbo
echo 125000000 > $RAPL/constraint_0_power_limit_uw
echo 200000000 > $RAPL/constraint_1_power_limit_uw
echo "no_turbo=$(cat /sys/devices/system/cpu/intel_pstate/no_turbo)" \
     "PL1=$(cat $RAPL/constraint_0_power_limit_uw)" \
     "PL2=$(cat $RAPL/constraint_1_power_limit_uw)"
