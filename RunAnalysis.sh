#!/bin/bash

# ###########################################################################
#? Function to get text files of forward and backward simulations

CopyTextFiles()
{
	#? Count log files
	list=( "$1"/"$2"/*log* )
	count=${#list[@]}

	if (( $count > 1 )); then
		echo " -- Simulation restarted $count times."

		#? Original run is always copied in last place. Number assigned to file is $count-1
		original=$((count-1))
		if (($original <10 ))
		then
			o_name="00$original"
		else
			o_name="0$original"
		fi
		#? j-index for restart log-files. Substract 2 since the file number starts at 0
		a=2  
		c=$((count-a))

		#? Copy all files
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
				cp "$1"/"$2"/00$i/order.txt_$var ProcessFiles/"$2"/order_$i\_$var.txt
				cp "$1"/"$2"/00$i/energy.txt_$var ProcessFiles/"$2"/energy_$i\_$var.txt
				cp "$1"/"$2"/00$i/pathensemble.txt_$var ProcessFiles/"$2"/pathensemble_$i\_$var.txt
			done

			cp "$1"/"$2"/00$i/order.txt ProcessFiles/"$2"/order_$i\_$o_name.txt
			cp "$1"/"$2"/00$i/energy.txt ProcessFiles/"$2"/energy_$i\_$o_name.txt
			cp "$1"/"$2"/00$i/pathensemble.txt ProcessFiles/"$2"/pathensemble_$i\_$o_name.txt
		done

	else
		echo " -- No restart files found."

		#? Copy all files
		for i in {0..9}; 
		do
			cp "$1"/"$2"/00$i/order.txt ProcessFiles/"$2"/order_00$i.txt
			cp "$1"/"$2"/00$i/energy.txt ProcessFiles/"$2"/energy_00$i.txt
			cp "$1"/"$2"/00$i/pathensemble.txt ProcessFiles/"$2"/pathensemble_00$i.txt
		done
	fi

	echo " -- All files have been copied."
}

# ###########################################################################
# clear

# echo "============================================"
# echo "============================================"
# echo " "
# if [ -d ./ProcessFiles ]
# then
# 	rm -r ProcessFiles
# fi

# echo " -- Creating directory for text files."
# mkdir ProcessFiles

#* Get path of current directory
path=$(pwd)
#* Path to TISa 
tisa='/home/hreyesp1/TISA'
# for i in AB BA; 
# do
# 	echo " "
# 	echo "Copying files from $i"
# 	mkdir ProcessFiles/$i
# 	CopyTextFiles "$path" "$i"
# 	echo "-------------------------"
# 	# cp  $i/OutputTextFiles/* ProcessFiles/$i
# done

echo " "
echo "////////////////////////////////////////////"
echo "////////////////////////////////////////////"
echo " "

#sbatch TISprocessing.jobscript
# conda activate tis
#python TISA.py --in ${path}
python Tisa.py --in ${path}

echo " "
echo "============================================"
echo "============================================"





