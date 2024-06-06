import sys
sys.path.append('/home/hreyesp1/Python_classes')
from matplotlib import pyplot as plt
from decimal    import *
from datetime   import timedelta
from natsort    import natsorted 
from RTiS.TISA  import reTIS
import numpy    as np
import os
import time
import warnings
import pathlib
import argparse

#. ########################################################################################################
#* Main code ==============================================================================================
starttime_total = time.perf_counter() 

#. ######################################################################################################
parser = argparse.ArgumentParser(description='Stores the path of the input file')
parser.add_argument('--input_path','-in',type=str,action='store')
args   = parser.parse_args()

#. ########################################################################################################
#* Global variables =====================================================================================
input_path = pathlib.Path(args.input_path)
retis      = reTIS(input_path)

#. ########################################################################################################
#* Get simulation seeed ...................................................................................
np.random.seed(retis.seed)

#. ########################################################################################################
#* Grab parameters to run parallel analysis =============================================================== 
parameters  = []
Directions  = [True,False]
values = [*retis.System_boundaries.values()]
for i in range(0,len(retis.System_boundaries),2):
    Part = i if i == 0 else 1
    dir  = 'AB' if Part == 0 else 'BC'
    paths           = natsorted([ f.path + '/' for f in os.scandir(retis.read_input['Process'+dir]) if f.is_dir()])
    interfaces_go   = np.linspace(values[i],values[i+1],10)
    interfaces_back = np.linspace(1-values[i+1],1-values[i],10)
    interfaz        = [interfaces_go, interfaces_back]
    parameters.append([paths,Directions,Part,interfaz])
#. Parallel implementation ................................................................................ 
outdata = retis.parallelizer(Function=retis.Main,fileNames=parameters)
#? Vacancy-cluster data ----------------------------------------------------------------------------------- 
densities, constants, ks = outdata[0]
Part1densities, dPart1densities  = densities[:,0], densities[:,1]
Cconstants, dca, dcb  = constants
mean_kAB1s, sem_kAB1s, mean_kBA1s, sem_kBA1s = ks
#? Cluster-Void data -------------------------------------------------------------------------------------- 
densities2, constants2, ks2 = outdata[1]
Part2densities, dPart2densities  = densities2[:,0], densities2[:,1]
Cconstants2, dca2, dcb2  = constants2[0], constants2[1], constants2[2]
mean_kAB2s, sem_kAB2s, mean_kBA2s, sem_kBA2s = ks2

#. ########################################################################################################
#* Probability density of complete process ===============================================================
conditione_af = np.where(retis.interfaces == retis.System_boundaries['A'])
t_index_af    = conditione_af[0][0] if len(conditione_af[0]) > 0 else np.abs(retis.interfaces - retis.System_boundaries['A']).argmin()
conditione_cf = np.where(retis.interfaces == retis.System_boundaries['C'])
t_index_cf    = conditione_cf[0][0] if len(conditione_cf[0]) > 0 else np.abs(retis.interfaces - retis.System_boundaries['C']).argmin()
#? Final density data ----------------------------------------------------------------------------------------
kAB_final     = mean_kAB2s*mean_kAB1s
kBA_final     = mean_kBA2s*mean_kBA1s
p_of_AB_in_A  = np.trapz(Part1densities[:t_index_af+1], dx=retis.dx)
p_of_AB_in_C  = np.trapz(Part1densities[t_index_cf:], dx=retis.dx) 
p_of_BC_in_A  = np.trapz(Part2densities[:t_index_af+1], dx=retis.dx) 
p_of_BC_in_C  = np.trapz(Part2densities[t_index_cf:], dx=retis.dx)
#? Uncertainties -------------------------------------------------------------------------------------------
error_kAB2final  = np.sqrt((sem_kAB1s*mean_kAB2s)**2 + (sem_kAB2s*mean_kAB1s)**2)
error_kBA2final  = np.sqrt((sem_kBA1s*mean_kBA2s)**2 + (sem_kBA2s*mean_kBA1s)**2)
sem_p_of_AB_in_A = np.sqrt(np.sum((np.array(dPart1densities[:t_index_af+1])*retis.dx)**2))
sem_p_of_AB_in_C = np.sqrt(np.sum((np.array(dPart1densities[t_index_cf:])*retis.dx)**2))
sem_p_of_BC_in_A = np.sqrt(np.sum((np.array(dPart2densities[:t_index_af+1])*retis.dx)**2))
sem_p_of_BC_in_C = np.sqrt(np.sum((np.array(dPart2densities[t_index_cf:])*retis.dx)**2))
#? Final probability density merge -------------------------------------------------------------------------
final_density_collections, Cconstants_final = retis.DetailedBalance(C1=kAB_final,C2=kBA_final,P11=p_of_AB_in_A,P12=p_of_AB_in_C,
                                                        P21=p_of_BC_in_A,P22=p_of_BC_in_C,Pd0=Part1densities,Pd1=Part2densities)
dca_final, dcb_final                        = retis.get_uncertainties(kAB=kAB_final,kBA=kBA_final,I1=p_of_AB_in_A,I2=p_of_AB_in_C,I3=p_of_BC_in_A,
                                                        I4=p_of_BC_in_C,dKAB=error_kAB2final,dKBA=error_kBA2final,dI1=sem_p_of_AB_in_A,dI2=sem_p_of_AB_in_C,
                                                        dI3=sem_p_of_BC_in_A,dI4=sem_p_of_BC_in_C)
dfinal_densities = [np.sqrt((Part1densities[i]*dca_final)**2 + (Part2densities[i]*dcb_final)**2 + (Cconstants_final['cA']*dPart1densities[i])**2 + (Cconstants_final['cB']*dPart2densities[i])**2) for i in range(len(final_density_collections))] 
#? Final detailed balance constants and uncertainties ------------------------------------------------------
af =  "%0.4f" % np.mean(Cconstants_final['cA']) if not retis.is_scientific_notation(np.mean(Cconstants_final['cA'])) else "%0.2e" % np.mean(Cconstants_final['cA'])
bf =  "%0.4f" % np.mean(Cconstants_final['cB']) if not retis.is_scientific_notation(np.mean(Cconstants_final['cB'])) else "%0.2e" % np.mean(Cconstants_final['cB'])
rcte_AB_f  = "%0.4f" % kAB_final if not retis.is_scientific_notation(kAB_final) else "%0.2e" % kAB_final
rcte_BA_f  = "%0.4f" % kBA_final if not retis.is_scientific_notation(kBA_final) else "%0.2e" % kBA_final
rcte_tot_f = "%0.4f" % (kAB_final + kBA_final) if not retis.is_scientific_notation(kAB_final + kBA_final) else "%0.2e" % (kAB_final + kBA_final)
af_sem =  "%0.4f" % dca_final if not retis.is_scientific_notation(dca_final) else "%0.2e" % dca_final
bf_sem =  "%0.4f" % dcb_final if not retis.is_scientific_notation(dcb_final) else "%0.2e" % dcb_final
AB_rcte_err = "%0.4f" % error_kAB2final if not retis.is_scientific_notation(error_kAB2final) else "%0.2e" % error_kAB2final
BA_rcte_err = "%0.4f" % error_kBA2final if not retis.is_scientific_notation(error_kBA2final) else "%0.2e" % error_kBA2final
err_final = np.sqrt(error_kAB2final**2 + error_kBA2final**2)
tot_rcte_err = "%0.4f" % err_final if not retis.is_scientific_notation(err_final) else "%0.2e" % (err_final) 

data_final, constants_final_log = retis.log_files(log_name='Tisa.log',data_name='Constants.log')
constants_final_log.write('Rate constant AB                  ' + str(rcte_AB_f) + " +/- " + str(AB_rcte_err) +'\n')
constants_final_log.write('Rate constant BA                  ' + str(rcte_BA_f) + " +/- " + str(BA_rcte_err) +'\n')
constants_final_log.write('Total rate constant               ' + str(rcte_tot_f) + " +/- " + str(tot_rcte_err) +'\n')
constants_final_log.write('cA:                               ' + str(af) + " +/- "+ str(af_sem) +'\n')
constants_final_log.write('cB:                               ' + str(bf) + " +/- "+ str(bf_sem) + '\n')
constants_final_log.flush() 

#. #########################################################################################################
#* Crossing probability per ensemble plot  =================================================================
Names = ['AB','BA','BC','CB']
for i,j in enumerate(retis.CrossingProbabilities_plot_list):
    plt.plot(range(1,len(j)+1),j,marker='^',linestyle='dashed',label=Names[i],fillstyle='none',markersize='7')
plt.xlabel('Ensemble')
plt.ylabel('Crossing probability')
plt.legend(title='Process')
namefig = str(retis.Temp) +'K_CrossProbs_per_Ensemble.pdf'
plt.savefig(retis.Figures_path / namefig)
plt.clf()
plt.cla()
plt.close()
#? Mean-density plot --------------------------------------------------------------------------------------
plt.errorbar(retis.interfaces,final_density_collections, yerr = dfinal_densities, fmt='',elinewidth=0.3,alpha=0.97,marker='^',fillstyle='none',markersize=3)
plt.xlim(retis.System_limits['In'],retis.System_limits['Fn'])
plt.ylim(0,max(final_density_collections)+max(dfinal_densities))
plt.xlabel('Progression parameter ($\lambda$)')
plt.ylabel('Probability density of states')
namefig = str(retis.Temp) + '_AverageDensityofStates_complete_process.pdf'
plt.savefig(retis.Figures_path / namefig)
plt.clf()
plt.cla()
plt.close()

#. #########################################################################################################
#* Free energy  ===========================================================================================
#? Ignore log(0) warnings
warnings.filterwarnings('ignore')  
# ! Remember to change cycles of ACF to 300
Free_energy = retis.get_FreeEnergy(final_density_collections,Rescale=True)     
error_Free_energy = (1 / final_density_collections)*dfinal_densities
#? Save final data into npy files -------------------------------------------------------------------------
# .Data saved in 1/kT units
if any(retis.read_input['OutFiles'] == x for x in ['yes','Yes','YES','y']):
    with open(retis.OutPath/'Mean_Fenergy.npy', 'wb') as f: np.save(f, np.array(Free_energy)); f.close()
    with open(retis.OutPath/'error_Fenergy.npy', 'wb') as f: np.save(f, np.array(error_Free_energy)); f.close()
    with open(retis.OutPath/'Final_probability_density.npy', 'wb') as f: np.save(f, np.array(final_density_collections)); f.close()
    with open(retis.OutPath/'error_probability_density.npy', 'wb') as f: np.save(f, np.array(dfinal_densities)); f.close()

#. ########################################################################################################
#* Final energy plot  =====================================================================================
#? Formatting --------------------------------------------------------------------------------------------- 
#? Plot and axis names------------------------------------------------------------------------------------- 
fe_name = str(retis.Temp) +'K_Free_energy.pdf'
plt.ylabel('Free energy difference (eV)')
plt.xlabel('Progression parameter ($\\lambda$)')
#? X-axis limits ------------------------------------------------------------------------------------------
if not 'C' in retis.System_boundaries.keys():
    x_high_lim = retis.System_boundaries['Bl']+ 0.05
else:
    x_high_lim = retis.System_boundaries['C']
plt.xlim([retis.System_limits['In']+0.05,x_high_lim])
#? Y-axis limits ------------------------------------------------------------------------------------------
f_max = max(np.nan_to_num(Free_energy,nan=0.0,posinf=0.0,neginf=0.0))
ymax = 0.5 
plt.ylim(0,ymax)
#? Hatch and labels for stable states ---------------------------------------------------------------------
if retis.read_input['StableStates'] == 'True':
    #? Hatch to fill stable states ------------------------------------------------------------------------
    plt.fill_between(np.linspace(0,retis.System_boundaries['A'],10), 0, 20, hatch="//",facecolor="none",edgecolor="darkgrey",linewidth=0,)
    plt.fill_between(np.linspace(retis.System_boundaries['Bl'],retis.System_boundaries['Bh'],10), 0, 20, alpha=1,hatch="//",facecolor="none",edgecolor="darkgrey",linewidth=0)
    #? Text box -------------------------------------------------------------------------------------------
    plt.text(retis.System_boundaries['A'] - 0.01, ymax-0.2, '\n'.join('Vacancies'), va='top', fontsize=11,backgroundcolor='white').set_bbox(dict(facecolor='white', alpha=0.7, edgecolor='white'))
    plt.text(retis.System_boundaries['Bl'] + 0.01, ymax-0.2, '\n'.join('Void'), va='top', fontsize=11).set_bbox(dict(facecolor='white', alpha=0.7, edgecolor='white'))
    if len(retis.System_boundaries.keys()) > 4:
        plt.fill_between(np.linspace(retis.System_boundaries['C'],0.43,10), 0, 20, alpha=1,hatch="//",facecolor="none",edgecolor="darkgrey",linewidth=0)
        #? Text box ---------------------------------------------------------------------------------------
        plt.text(retis.System_boundaries['C'] - 0.01, ymax-0.5 , '\n'.join('Void'), va='top', fontsize=11).set_bbox(dict(facecolor='white', alpha=0.7, edgecolor='white'))
#. Plot the energy ---------------------------------------------------------------------------------------- 
if retis.read_input['PlotType'] == 'Marker' or retis.read_input['PlotType'] == 'marker' or retis.read_input['PlotType'] == 'MARKER':
    #? Default. Increase value of multiplo to remove points for better visibility of error bars
    multiplo              = 1
    Free_energy           = [Free_energy[i]*(retis.k*retis.Temp) for i in range(len(Free_energy)) if i%multiplo == 0]
    error_Free_energy     = [error_Free_energy[i]*(retis.k*retis.Temp) for i in range(len(error_Free_energy)) if i%multiplo == 0 ]
    Complete_interfaces   = [retis.interfaces[i] for i in range(len(retis.interfaces)) if i%multiplo == 0 ]
    plt.errorbar(Complete_interfaces, Free_energy,yerr = error_Free_energy, fmt='',elinewidth=0.75,alpha=0.9,marker='8',fillstyle='none')
elif retis.read_input['PlotType'] == 'Line' or retis.read_input['PlotType'] == 'line' or retis.read_input['PlotType'] == 'LINE':
    plt.errorbar(retis.interfaces,Free_energy*(retis.k*retis.Temp),yerr=error_Free_energy*(retis.k*retis.Temp),elinewidth=0.75,alpha=0.9,ecolor='steelblue',color='b',fmt='none')
#? Save figure -------------------------------------------------------------------------------------------- 
plt.tight_layout()
plt.savefig(retis.Figures_path / fe_name)

#. ########################################################################################################
#* Print total wall time and close log files ============================================================== 
duration_total = timedelta(seconds=time.perf_counter()-starttime_total)

data_final.write('============================================\n')
data_final.write('TIS analysis completed.\n')
data_final.write('   Total calculation time :' +  str(duration_total) +'\n')
data_final.write('\n')
data_final.flush()
data_final.close()

constants_final_log.flush()
constants_final_log.close()

retis.compact_files(Name='Tisa.log',Out_name='TISA.log')
retis.compact_files(Name='Constants.log',Out_name='Constants_data.log')