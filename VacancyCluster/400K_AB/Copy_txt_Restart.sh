#!/bin/bash
# Change j-index to number of restarts made
for i in {0..9}; 
do
	for j in {0..1};
	do
		cp ../00$i/order.txt_00$j order_$i\_00$j.txt
		cp ../00$i/energy.txt_00$j energy_$i\_00$j.txt
		cp ../00$i/pathensemble.txt_00$j pathensemble_$i\_00$j.txt
	done

	cp ../00$i/order.txt order_$i\_002.txt
	cp ../00$i/energy.txt energy_$i\_002.txt
	cp ../00$i/pathensemble.txt pathensemble_$i\_002.txt
done

