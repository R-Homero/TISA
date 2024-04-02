#!/bin/bash
# Change j-index to number of restarts made
for i in {0..9}; 
do
	for j in {10..16};
	do
		cp ../00$i/order.txt_0$j order_$i\_00$j.txt
		cp ../00$i/energy.txt_0$j energy_$i\_00$j.txt
		cp ../00$i/pathensemble.txt_0$j pathensemble_$i\_00$j.txt
	done

	cp ../00$i/order.txt order_$i\_0017.txt
	cp ../00$i/energy.txt energy_$i\_0017.txt
	cp ../00$i/pathensemble.txt pathensemble_$i\_0017.txt
done

