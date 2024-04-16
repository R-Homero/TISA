#!/bin/bash

clear

echo "========================================="
if [ ! -d ./OutputTextFiles ]
then
	echo " -- Creating directory for files."
	mkdir OutputTextFiles
fi


# Count log files
list=( *log* )
count=${#list[@]}

if (( $count > 1 )); then
	echo " -- $count restart files found."

	# Original run is always copied in last place. Number assigned to file is $count-1
	original=$((count-1))
	if (($original <10 ))
	then
		o_name="00$original"
	else
		o_name="0$original"
	fi
	# j-index for restart log-files.
	# Necessary to substract 2 since the file number starts at 0
	a=2  
	c=$((count-a))

	# Copy all files
	for i in {0..9}; 
	do
		for (( j = 0; j <= $c; j++ )) 
		do
			if (($j < 10))
			then
				var="00$j"
			else
				var="0$j"
			fi
			cp 00$i/order.txt_$var OutputTextFiles/order_$i\_$var.txt
			cp 00$i/energy.txt_$var OutputTextFiles/energy_$i\_$var.txt
			cp 00$i/pathensemble.txt_$var OutputTextFiles/pathensemble_$i\_$var.txt
		done

		cp 00$i/order.txt OutputTextFiles/order_$i\_$o_name.txt
		cp 00$i/energy.txt OutputTextFiles/energy_$i\_$o_name.txt
		cp 00$i/pathensemble.txt OutputTextFiles/pathensemble_$i\_$o_name.txt
	done

else
	echo " -- No restart files found."

	# Copy all files
	for i in {0..9}; 
	do
		cp 00$i/order.txt OutputTextFiles/order_00$i.txt
		cp 00$i/energy.txt OutputTextFiles/energy_00$i.txt
		cp 00$i/pathensemble.txt OutputTextFiles/pathensemble_00$i.txt
	done
fi

echo " -- All files have been copied."
