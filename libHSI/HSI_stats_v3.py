# -*- coding: utf-8 -*-
"""
Created on Sun Jun  1 19:15:37 2025

@author: nrichard

        File    : HSI_stats_v3.py
        Date    : 10/09/2025
        Status  : In Course (candidates, references and axis extraction for 
                             spectral data is to finish anda validate)
        
        Current use : non-linear filtering (median, alternate sequential...) and
                      mathematical morphorlogy
        
        Comments: based on the class SpectralImage (HSI_spectral_Image_v2.py)
                    library of distance & divergence functionsand numpy 
                    functions (np.unique() fct)
        
        Functions: 
            - mean_spectrum() : marginal averaging
            - median_spectrum_VMF() : vector median filtering (closer to all
                                                               others)
            - median_spectrum_2_avg() : closer spectrum to the marginal average
                                        (waiting for implementation)
            - CRA_rank() :      rank all the spectra from a list or image using
                                the CRA ordering and 2 references for rank 
                                filtering or median extraction.
                                    (waiting for implementation)
           - extract_ref_candidates : automatic extraction of candidates for
                              the reference extraction (new version)
           - extract_refs() : automatic reference extractions from the
                               convex hull of the spectral list.
           - extract_axes() : automatic extraction of the reference axes requi-
                              red by the multivariate mathematical morphology. 
                                     
                                     
            
            
rappel PEP8 : 
    https://peps.python.org/pep-0008/#method-names-and-instance-variables
    Nommage :   style snake_case pour les noms de variables et de fonctions.
                CamelCase pour Les noms de classes .
                MAJUSCULE avec des underscores pour Les constantes 
                
rappel equations and objects in docstring : 
    https://gertingold.github.io/tools4scicomp/documenting.html
    https://sphinx-rtd-trial.readthedocs.io/en/latest/ext/math.html
    inline ==> :math:` eq ` (using the altgr + 7);        offline ==> .. math::  

"""
###############################################################################
#####       I. Zone d'import des librairie
###############################################################################

import numpy             as np 
import scipy             as sp
import copy 
import matplotlib.pyplot as plt

## librairies personnelles
##sys.path.append('..\\spectral_libraries_2025\\')
import HSI_spectral_image_v2          as HSI_img
import HSI_distances_v2               as HSI_dist


###############################################################################
#####       II. Zone des constantes
###############################################################################
DEBUG = 1 ## Debug = 0 : no intermediate print
          ##         1 : some intermediate print to follow the activity
          ##         2 : all the print for Debug mode


###############################################################################
#####       III. Zone de déclaration des fonctions
###############################################################################

def mean_spectrum(HSI:HSI_img):
    r'''
    Extract the mean spectrum from a HSI_image object (for a basic list, the 
    HSI image can be a 1 line image !)
    The mean spectrum is defined in a marginal way:
        
    .. math::
        S_{\mu}(\lambda) = \frac{\sum_{i=0}^{N_S -1} S_i(\lambda)}{N_S}

    Avec :math:`N_S` the number of spectra in the spectral set/image.
    
    Parameters
    ----------
    HSI : SpectralImage object
         Object from SpectralImage class having the waves array.
    
    Returns
    -------
    mean_spec : HSI Object with 1 data element. 
        The average spectrum inside an object embedding all the required 
        informations.

    '''
    ## 1.0: copy the HSI to duplicate the metadata
    mean_spec = HSI.sub_img(coord=[0,1,0,1])
     
    mean_spec.name = 'mean spectrum of ' + HSI.name
    mean_spec.data[0,0,:] = (mean_spec.data.mean(axis =1)).mean(axis=0)
    
    mean_spec.nb_lg = 1
    mean_spec.nb_col = 1
      
    return mean_spec

###############################################################################

def median_spectrum_VMF(HSI, dist_fct):
    '''
    Extract the median spectrum from a spectrum list inside an HSI_image object
    (for a basic list, the HSI image can be a 1 line image !)
    The median is defined as the Vector Median Filter from Astola, so the closer
    to all the others using a cumulated distance.
    
    The cumulated distance from each spectrum to all the others induces a large
    computational cost.

    Parameters
    ----------
    HSI : SpectralImage object
         Object from SpectralImage class having the waves array.
    dist_fct : TYPE
        the distance function to process the average distance.

    Returns
    -------
    median : 1D numpy array 
        the spectrum defined by its reflectance or radiance values.
    median_location : np.uint
        the location (index) of the median in the HSI list 
    '''
    ## 1.0: transform the hypercube into a 2D array (nb_lg x nb_col, nb_bands)
    nb_pixels = HSI.nb_lg * HSI.nb_col
    spectral_list = np.reshape(HSI.data, (nb_pixels, HSI.nb_bands))
    
    ## 2.0 : process the cumulated distance of each spectrum to all others
    cumulated_dist  = np.zeros( nb_pixels, dtype= np.float64)
    
    for i in range(nb_pixels):
        Ref = spectral_list[i]
        dist2ref   = HSI_dist.KLPD(Ref , spectral_list , HSI.waves).sum(axis=1)
        cumulated_dist[i] = dist2ref.sum()
        
    ## extract the position of the minimal cumulated distance : median location
    median_location = np.argmin(cumulated_dist)
    median =spectral_list[median_location,:]   

    return (median, median_location)

###############################################################################

def median_spectrum_2_avg(HSI):
    '''
    Extract the median spectrum from a spectrum list inside an HSI_image object
    (for a basic list, the HSI image can be a 1 line image !)
    The median is defined as the existing closer spectrum from the average 
    marginal spectrum.
    
   The marginal average is processed using a L2 norm at each wavelength.

    Parameters
    ----------
    HSI : SpectralImage object
         Object from SpectralImage class having the waves array.
    dist_fct : function name
        the distance function to process the average distance.

    Returns
    -------
    median : 1D numpy array 
        the spectrum defined by its reflectance or radiance values.
    median_location : np.uint
        the location (index) of the median in the HSI list 

    '''
    
    print("Not yet implemented : to do")
    median = np.NAN
    median_location = np.NAN
    return (median, median_location)

###############################################################################

def CRA_rank(HSI, o_plus_infty, o_minus_infty, dist_fct):
    """
    
    To write soon from the CRA_ordering. For median and rank filtering, we need
    to preservenumber of spectra or color in the single spectral list using
    the CRA ordering (the CRA ordering fct for morphological purpose merges
    at the same level all the spectra having the same rank in the list of 
    unique spectra)

    Parameters
    ----------
    HSI : SpectralImage object
         Object from SpectralImage class having the waves array.
    o_plus_infty:
       A spectrum (SpectralImage of 1 pixel). the spectrum can be 
       extracted from the spectral image using : S1 = specimg.sub_img()
       (b.e. :  o_plus_infty = specimg.sub_img(coord=[0, 1, 0, 1]))
    o_minus_infty:
       A spectrum (SpectralImage of 1 pixel)
    dist_fct : function name
       the distance function to process the average distance.
       
    Returns:
    --------
    CRA_rank : rank of the spectra from the closest to O^-\infty to O^+\infty
               CRA_rank[0]               : give the index of the min
               CRA_rank[-1]              : give the index of the max
               CRA_rank[ CRA_rank.size // 2 ] : give the index of the median.

    """
   
    CRA_rank = np.NAN 
    return CRA_rank

###############################################################################

def extract_candidates(spec_img, max_candidates, 
                           bin_count, dist_fct, display = False):
    '''
    extract a set of colour/spectral coordinates (expressed in CIELAB) who are
    at the border of the convex-hull of the colour/spectral set. They are 
    defined as being:
        - the farther from the mean colour/spectrum (total distance)
        - or the farther on at least one channel from the mean colour/spectrum
           (partial distance per channel)
           
    A test is added to reduce the candidate list to a maximal number of candi-
    dates, to avoid memory overpass in reference extraction.
        
    Require a distance function splitting the distance in subparts that can be
    combine to produce the total distance. (DL, Da, Da)<==> DE for colour, or
    (DG, DW) <==> KLPD for example.
    
    Sequence :
    ----------      
        - For mathematical morphology :
            extract_candidates() ==> extract_references ==> extract_axis
        - For statistica analyss :
            extract_candidates() ==> extract_references 
    
    Notes
    -----
        Validated only in the colour case (27/08/2025) !
        ------------------------------------------------
    
        The data of the Spectral Image class mut be organized as a list of 
        colour/spectra, so as a (n, 1, K) array, with n the pixel count, and
        K the channel count.
    
        Always the discussion : to consider the whole set (higher complexity), 
        or the unique spectra for the extraction of reference candidates. 
        due to numpy performances, computational cost is reduced.

    Parameters
    ----------
    spec_img : SpectralImage object
         Object from SpectralImage class, with image.data organized as a list
         of colour or spectra
    max_candidates : np.uint
        Maximal number of candidates to extract (final list can be shorter).
    bin_count : np.uint
        Number of bins for the histogram processing of the total distance 
        histogram, Sturges rules is well adapted. The number is multiplied by 2 
        for the partial distances.    
    
    dist_fct : function name
        name of the difference function to use during the processing 
        HSI_distance.delta_E, or HSI_distance.KLPD()
        
    display : Boolean (True or False)
        By default equal to False. If True, display the figure of the distance
        to average and the extracted candidates

    Returns
    -------
    candidates_loc: 1D  array of np.uint
        index in the colour/spectral list of the reference sscandidates
    '''
    
    if (spec_img.nb_col != 1):
        print('ERROR')
        print("ERROR extract_ref_candidaites : the SpectralImage data array " +
              "must be defined as (nb_pixels, 1, nb_channels) \n")
        print("ERROR")
        return(-1)
    
    
    ## Step 1.0: process the difference to the average spectrum/color
    avg_spec = mean_spectrum(spec_img)
    if (dist_fct == HSI_dist.Delta_E):
        D_total, D_partial = dist_fct(spec_img, avg_spec)
        
    elif (dist_fct == HSI_dist.KLPD):
        D_partial = dist_fct(spec_img, avg_spec)
        D_total   = D_partial.sum(axis=1)
        
    ## Step 2.0 : process the histograms to extract the histogram queues
    histo_D_total   = np.histogram(D_total, bins = bin_count)
    histo_D_partial = np.histogramdd(D_partial, bins = bin_count*2)
    
    ## Step 3.0 : extract the locations corresponding to the constraint set:
        ## far from the average, so owning to the final bin of D_total_histo
        ## on the extmities on each axis 
    if (dist_fct == HSI_dist.Delta_E):
        ## max_candidates references are to extract from the 7 groups
        nb_per_group = int(max_candidates/7)
        
        ## np.nonzero( cond ) : return a tupple of array. array[0] = the 
        ##                      indices respecting the condition
        loc=[] # a list of arrays having the indices
               # loc[0] : array of indices of pixels farther from the average
               # loc[1] : array of pixels farther (min) and before the mean on L axis
               # loc[2] : array of pixels farther (min) and after  the mean on L axis
               # loc[3] : array of pixels farther (min) and before the mean on a axis
               # loc[4] : array of pixels farther (min) and after the mean on a axis
               # loc[5] : array of pixels farther (min) and before the mean on b axis
               # loc[6] : array of pixels farther (min) and after  the mean on b axis
               
        ## 3 partial axis : DL, Da, Db
        # loc = np.nonzero( ( D_total        > histo_D_total[1][-2] )     |
        #                   ( D_partial[:,0] < histo_D_partial[1][0][1])  |
        #                   ( D_partial[:,0] > histo_D_partial[1][0][-2]) |
        #                   ( D_partial[:,1] < histo_D_partial[1][1][1])  |
        #                   ( D_partial[:,1] > histo_D_partial[1][1][-2]) |
        #                   ( D_partial[:,2] < histo_D_partial[1][2][1])  |
        #                   ( D_partial[:,2] > histo_D_partial[1][2][-2]) 
        #                 )
        loc.append( np.array( np.nonzero( D_total        > histo_D_total[1][-2]      )[0] ) )
        loc.append( np.array( np.nonzero( D_partial[:,0] < histo_D_partial[1][0][1]  )[0] ) )
        loc.append( np.array( np.nonzero( D_partial[:,0] > histo_D_partial[1][0][-2] )[0] ) )
        loc.append( np.array( np.nonzero( D_partial[:,1] < histo_D_partial[1][1][1]  )[0] ) )
        loc.append( np.array( np.nonzero( D_partial[:,1] > histo_D_partial[1][1][-2] )[0] ) )
        loc.append( np.array( np.nonzero( D_partial[:,2] < histo_D_partial[1][2][1]  )[0] ) )
        loc.append( np.array( np.nonzero( D_partial[:,2] > histo_D_partial[1][2][-2] )[0] ) )

        
        
        ## extract the farther spectra / colour according to the total distance
        if (loc[0].size <=  nb_per_group):
            candidates_loc = loc[0]
        else :
            ## rank the selected candidates and select the farther ones
            ## they are at the end after the sorting
            res = np.unique(D_total[loc[0]], return_index=True)
            candidates_loc = loc[0][res[1][-nb_per_group:]]
                            
        ## For the 3 colour axes:
        for i in range(1,6,2):
            ## select the indices of pixels farther and before the average
            if (loc[i].size <=  nb_per_group):
                candidates_loc = np.concatenate( (candidates_loc, loc[i]), axis = 0)
            else :
                ## rank the selected candidates and select the farther ones
                ## they are at the end after the sorting
                res = np.unique(D_total[loc[i]], return_index=True)
                candidates_loc = np.concatenate( (candidates_loc,loc[i][res[1][0:nb_per_group]]), axis = 0)
            
            ## select the indices of pixels father and after the average
            if (loc[i+1].size <=  nb_per_group):
                candidates_loc = np.concatenate( (candidates_loc, loc[i+1]), axis = 0)
            else :
                ## rank the selected candidates and select the farther ones
                ## they are at the end after the sorting
                res = np.unique(D_total[loc[i+1]], return_index=True)
                candidates_loc = np.concatenate( (candidates_loc,loc[i+1][res[1][-nb_per_group:]]), axis = 0)
            
                            
    elif (dist_fct == HSI_dist.KLPD):
        ## only two partial axis : DG, DW
        loc = np.nonzero( ( D_total        > histo_D_total[1][-2] )     |
                          ( D_partial[:,0] < histo_D_partial[1][0][1])  |
                          ( D_partial[:,0] > histo_D_partial[1][0][-2]) |
                          ( D_partial[:,1] < histo_D_partial[1][1][1])  |
                          ( D_partial[:,1] > histo_D_partial[1][1][-2]) 
                        )
        
        candidates_loc = loc[0]
    
    ## Step 4.0 : reduce if necessary the candidate list
    
    ## Step 5.0 : display the 3D plots of candiates
    
    if (display == True):
        if (dist_fct == HSI_dist.Delta_E):
            ## 3D control plot of the initial distances
            ## subsampling selecting 1 pixel every 25 ones on each axe
            fig=plt.figure()
            ax = fig.add_subplot(projection ='3d')
            ax.scatter(D_partial[0::25,0], 
                       D_partial[0::25,1], 
                       D_partial[0::25,2])
            ax.set_title("Colour Differences in (DL, Da, Db) to the average")
        
            ax.set_xlabel('DL')
            ax.set_ylabel('Da')
            ax.set_zlabel('Db ')
            
            plt.show()
            
            ## 3D control plot of the candidates
            fig=plt.figure()
            ax = fig.add_subplot(projection ='3d')
            ax.scatter( D_partial[candidates_loc, 0],
                        D_partial[candidates_loc, 1],
                        D_partial[candidates_loc, 2]
                      )
                
            ax.set_title(str(candidates_loc.size) + " extracted candidates")
        
            ax.set_xlabel('DL')
            ax.set_ylabel('Da')
            ax.set_zlabel('Db ')
            
            plt.show()
            
        else:
            print("INFO : display not yet implemented for the spectral case")
            
    ## Step 6.0 ! retuen the candidate list (indexes from the specimg list)
    return candidates_loc

###############################################################################

def extract_references( spec_img, candidates_loc, nb_ref, bins, dist_fct, display = False):
    '''
    Extract the multivariate references maximising the total entropy calculated
    in the spectral/colour difference space. 
    
    Sequence :
    ----------      
        - For mathematical morphology :
            extract_candidates() ==> extract_references ==> extract_axis
        - For statistica analyss :
            extract_candidates() ==> extract_references 
    
    Note : 
    ------ 
        This function don't use np.histogramdd() due to memory limitations, but
        process  the histogram considering its sparsity using the np.unique() 
        function.
        
        
    Parameters
    ----------
    spec_img : SpectralImage Object
        Object from SpectralImage class, with image.data organized as a list
        of colour or spectra: (nb_pixels, 1, nb_channels)
    candidates_loc : np 1D array
        index of the location in the colour/spectral list of the candidates.
    nb_ref : np.uint
        number of references to extract
    bins : np.uint
        number of bins for the histogram processing.
    dist_fct : fct name
        name of the difference function to use during the processing 
        HSI_distance.delta_E, or HSI_distance.KLPD()
    display : boolean (True or False), optional )
        If True, display the figure of the references in a trichromatic space, 
        or as spectral functions. The default is False.

    Returns
    -------
    ref_loc : np 1D array of uint
        index of the location in the spectral/colour list of the references. 
        Important, to find the initial coordinates (in RGB for example), if a 
        transposed image in CIELAB for example has beed used as specimg.
    ref_img : SpectralImage object
        SpectralImage with the list of the references as colour or spectra
        extracted from the specimg argument.
    entropy : np 1D array
        Total entropy evolution according to the selected references.

    '''
    ## Preliminary step: create a 1 spectrum image, and the return objects
    candidate_img = spec_img.sub_img(coord=[0,1,0,1])
    
    entropy = np.zeros(nb_ref, dtype = np.float32)
    ref_loc = np.zeros(nb_ref, dtype = np.uint32)
    ref_img = spec_img.sub_img(coord=[0,nb_ref,0,1]) 
    
    nb_samples = spec_img.nb_lg * spec_img.nb_col
    
    ## Step 1.0 : Process the distance between each candidate and the samples
    ##            Create a list of 1D array, to overpass the limitation of
    ##            contiguous memory places
    dist_2_cand = []
    mini = []  ## to calculate the histograms on the same range
    maxi = []
    
    ## Loop on all the reference candidates
    for i,candidate in enumerate(candidates_loc):
        candidate_img.data[0,0,:] = spec_img.data[candidate, 0, :]    
        
        if (dist_fct == HSI_dist.Delta_E): 
            dist_total = dist_fct(spec_img, candidate_img)[0]
            
        elif (dist_fct == HSI_dist.KLPD): 
            dist_total = dist_fct(spec_img, candidate_img).sum(axis=1)
        
        dist_2_cand.append(dist_total)
        mini.append(dist_total.min())
        maxi.append(dist_total.max())
        
    ## Step 2.0 : define the bins, on a common range for all the candidates
    ##            To discuss for confirmation
    ##
    range_min = min(mini)
    range_max = max(maxi)
    delta     = (range_max - range_min) / bins
    
    for i,candidate in enumerate(candidates_loc):
        ##  transform the distance into an index (n.uint) : computing acceleration
        dist_2_cand[i] = dist_2_cand[i] // delta
    
    ## Step 3.0 : Select as first reference, those having the higher entropy
    ##            of the histogram of spectral/colour differences
    current_entropy =0
    
    for i,candidate in enumerate(candidates_loc):
        ## 3.1 : Alternative to histogram:
        ##          res[0] <== the array of unique values
        ##          res[1] <== the count associated to each index
           
        res = np.unique(dist_2_cand[i], 
                        axis=0,
                        return_counts = True)
        histo = res[1]/res[1].sum()
        
        ## 3.2 : process the associated entropy. Due to the manual processing, 
        ##       no null values in the histogram processing !
        
        current_entropy = sp.stats.entropy( histo )
        
        print("i : " + str(i) + ", candidat : "+ str(candidate) + 
              ",  entropy : " + str(current_entropy)  )
        
        
        ## 3.3 : test if current entropy is the higher ones
        if current_entropy > entropy[0]:
            entropy[0]    = current_entropy
            ref_loc[0]    = candidate      
            ref_i         = i              ## to store, for np.delete() later
            ref_dist      = dist_2_cand[i] ## to add in ref_array later
            
    ## 3.4 : Add the distance table to the total array of distance
    ##       Remove the selected reference from the candidate array
    print("-------------------------------------------------------------")
    print("selected candidat ==> i : " + str(ref_i) + ", candidat : " + 
          str(ref_loc[0]) +  " , entropy : " + str(entropy[0])  )
    
    candidates_loc = np.delete(candidates_loc, ref_i) ## remove from candidate list
    del dist_2_cand[ref_i]  ## remove also from the list of distance arrays
    
    ref_dist = ref_dist.reshape( (nb_samples, 1) )## require to add new colums later
    
    ## Step 3.0 : iteratively extract all the expected references following the
    ##            same construction
    
    ## Loop to find the second, then the third, ... references
    for j in np.arange(1, nb_ref):
        ## 3.1 : construct the array of distances ( normalized by delta)
        current_dist_2_refs = np.zeros( (nb_samples, j+1) )
        current_dist_2_refs[ :, 0:j ] = ref_dist
        
        # 3.2 : Loop to find in the reduced set of candidates the new reference
        for i,candidate in enumerate(candidates_loc):
            ## add a last colum, the distance to the candidates
            ## using updated lists
            current_dist_2_refs[ :, j ] = dist_2_cand[i]
            
            ## 3.1 : Alternative to histogram:
            ##          res[0] <== the array of unique values
            ##          res[1] <== the count associated to each index
               
            res = np.unique(current_dist_2_refs, 
                            axis=0,
                            return_counts = True)
            histo = res[1]/res[1].sum()
            
            ## 3.2 : process the associated entropy. Due to the manual processing, 
            ##       no null values in the histogram processing !
            
            current_entropy = sp.stats.entropy( histo )
            
            print("i : " + str(i) + ", candidat : "+ str(candidate) + 
                  ",  entropy : " + str(current_entropy)  )
            
            
            ## 3.3 : test if current entropy is the higher ones
            if current_entropy > entropy[j]:
                entropy[j]    = current_entropy
                ref_loc[j]    = candidate      
                ref_i         = i              ## to store, for np.delete() later
                ref_dist      = current_dist_2_refs ## for the following loop 'i' 
            
        ## 3.4 : selected reference
        print("--------------------------------------------------------------")
        print("reference No "+ str(j) +"==>" + "ref_loc : " + str(ref_loc[j]) + 
              "Entropy : " + str(entropy[j]))
        print(" \n")
        
        ## 3.5 : remove the selected reference from the lists 
        candidates_loc = np.delete(candidates_loc, ref_i) ## remove from candidate list
        del dist_2_cand[ref_i]  ## remove also from the list of distance arrays
        
        
        
    ## Step 4.0 : construct the SpectralImage object of references.
    ##            and returns the expected elements
    ref_img.data[:,0,:] = spec_img.data[ref_loc,0,:]
    
    return (ref_loc, ref_img, entropy)

##############################################################################

def extract_axis( spec_img, ref_loc, dist_fct, display = False, order_align=True):    
    '''
    Extract the axes required to perform the mathematical moprhology from
    the extracted references (obtained from the extracted candidates). One
    axe is relatedd to one reference, as the being its spectra or colour being
    the closer to the symetric facing the average of the spec_img distribution.
    
    sequence :
        extract_candidates() ==> extract_references ==> extract_axis

    Parameters
    ----------
    spec_img : SpectralImage Object
        Object from SpectralImage class, with image.data organized as a list
        of colour or spectra: (nb_pixels, 1, nb_channels)
    ref_loc : np 1D array
        indices of the location in the colour/spectral list of the references.
    dist_fct : fct name
        name of the difference function to use during the processing 
        HSI_distance.delta_E, or HSI_distance.KLPD()
    display : boolean, optional
        create a figure to display the axis. The default is False.
    order_align : boolean, optional
         order the axis from the bigger one to the smaller one, then align them
         from the minimal coordinates to the maximal. The default is True.

    Returns
    -------
    ref_axes : 1D array of coordinates
        ref_axis[i]   = extracted reference index from ref_loc and spec_img
        ref_axis[i+1] = reference index of the closer sample to the symetrical 
                        refence of ref_axis[i] according to the center of the 
                        distribution of specimg
    
    ref_img : SpectralImage object
        Image with the values extracted from specimg of the reference.
        n lignes, 1 column image
    '''
    
    ref_axis = np.zeros( 2*ref_loc.shape[0], dtype = np.uint32)
    ref_img = spec_img.sub_img(coord=[0, 2*ref_loc.shape[0], 0, 1]) 
    candidate_img = spec_img.sub_img(coord=[0,1,0,1])
    
    ## Step 1 : process the average location ==> one pixel Spectral_Image
    avg_spec = mean_spectrum(spec_img).data[0,0,:]
    if (DEBUG >=1) :
        print("extract_axis : spec_img average at " + str(avg_spec) )
    
    ## Step 2 : process the artificial symetrical coordinaes
    
    artificial_coord = 2*np.tile(avg_spec, (ref_loc.shape[0], 1)) \
                       - spec_img.data[ref_loc,0,:]
    
    ## Step 3 : search the closer spectrum to the artificial location
    for i in range(ref_loc.shape[0]):
         ## 3.1 : process the distance between the artificial coord and distrib
         candidate_img.data[0, 0, :] = artificial_coord[i,:]   
         
         if (dist_fct == HSI_dist.Delta_E): 
             dist_total = dist_fct(spec_img, candidate_img)[0]
             
         elif (dist_fct == HSI_dist.KLPD): 
             dist_total = dist_fct(spec_img, candidate_img).sum(axis=1)
             
         ## 3.2 : select the closer sample to the artifical coord
         res = np.argmin(dist_total)
         
         ## 3.3 : store the proposition
         ref_axis[i*2] = ref_loc[i]
         ref_axis[i*2+1] = res
         
         ref_img.data[2*i  , 0, :] = spec_img.data[ref_loc[i], 0, :]
         ref_img.data[2*i+1, 0, :] = spec_img.data[res, 0, :]
    
    # for i,ref in enumerate(ref_loc):
      
    ##    
    ## Step 4 : order and align axis
    ##
    ## ATTENTION : ORDRE DES AXES VALIDES POUR LA COULEUR ET 2 AXES !!!!!
    ##
    ##
    print("-----------------------------------------------------------------")
    print(" space Lab")
    print(" axe 0 : ", ref_img.data[0  , 0, :], "--> ", ref_img.data[1 , 0, :])
    print("         [", ref_axis[0], " , ", ref_axis[1] , " ]")
    print(" axe 1 : ", ref_img.data[2  , 0, :], "--> ", ref_img.data[3 , 0, :])
    print("         [", ref_axis[2], " , ", ref_axis[3] , " ]")
    print("-----------------------------------------------------------------")
    
    
    if (order_align == True):
        ## 4.1 order the axis: first one close to the luminance axis, 
        ##     for colour image, don't forget that the color space = Lab
        ##     So a natural ordering appear == L axis, then a axis, then b axis
        ##
       
        score = np.zeros(ref_loc.shape[0], dtype = np.float32)
        
        ## 4.1.1 : search between the reference pair those with the higher 
        ##         luminance 
        for i in range (ref_loc.shape[0]):
            score[i]= max(ref_img.data[2*i  , 0, 0], 
                          ref_img.data[2*i+1, 0, 0]     )
      
        rank = np.argmax(score)
        
        ## 4.1.2 : exchange the reference and location if necessary
        ##         temp = Val1 avec copy physique
        ##         Val1 = Val2
        ##         Val2 = temp
        if (rank != 0 ): 
            print("Axe permutation")
            ## 4.1.2.a : swap the Lab coordinates
            ##           require struct copy, to avoid pb due to copy of references
            temp_0= ref_img.data[2*rank, 0, :].copy()
            temp_1 = ref_img.data[2*rank+1, 0, :].copy()
            
            ref_img.data[2*rank,   0, :] = ref_img.data[0, 0 ,:] 
            ref_img.data[2*rank+1, 0, :] = ref_img.data[1, 0 ,:] 
            
            ref_img.data[0, 0 :] = temp_0 
            ref_img.data[1, 0 :] = temp_1
            
            ## 4.1.2.b : swap the indices            
            temp_coord_0 = ref_axis[rank*2].copy()
            temp_coord_1 = ref_axis[rank*2+1].copy()
            
            ref_axis[rank*2] = ref_axis[0]
            ref_axis[rank*2+1] = ref_axis[1]
            
            ref_axis[0] = temp_coord_0
            ref_axis[1] = temp_coord_1
            
            
        ## 4.2 : inverse if necessary the extremity of each axis
        ##       for each axis : test where is the max, and swap if necessary
        ##
        for i in range (ref_loc.shape[0]):
            if (ref_img.data[2*i, 0 ,:].sum() >  ref_img.data[2*i+1, 0 ,:].sum() ):
                print("axe ", i, " ==> axe inversion")
                ## Swap the Lab coordinates
                ## Require a trict copy to avoid pb due to memory reference copy
                temp_0 = ref_img.data[2*i+1, 0 ,:].copy()
                ref_img.data[2*i+1, 0 ,:] = ref_img.data[2*i, 0 ,:]
                ref_img.data[2*i, 0 ,:] = temp_0
                
                ##swap the indices
                temp_coord_0 = ref_axis[2*i+1]
                ref_axis[2*i+1] = ref_axis[2*i]
                ref_axis[2*i] = temp_coord_0
                
    ## end if order_align            
            
    return (ref_axis, ref_img)