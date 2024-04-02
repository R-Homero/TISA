#!/bin/bash

for replica in {0..9}
do
    for i in {10..17}
    do
        mv ClusterVoid/400K_AB/energy_${replica}_00$i.txt ClusterVoid/400K_AB/energy_${replica}_0$i.txt
        mv ClusterVoid/400K_AB/order_${replica}_00$i.txt ClusterVoid/400K_AB/order_${replica}_0$i.txt
        mv ClusterVoid/400K_AB/pathensemble_${replica}_00$i.txt ClusterVoid/400K_AB/pathensemble_${replica}_0$i.txt
    done
done