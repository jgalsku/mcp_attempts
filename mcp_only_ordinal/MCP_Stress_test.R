
# Load libraries (no need for lib.loc; .libPaths() already includes libdir)
library(yada)
library(doParallel)
library(caret)

# Print package version
cat("yada package version:\n")
print(packageVersion("yada"))

# If available, use the internal version function
if ("yada_version" %in% ls("package:yada")) {
        cat("\nyada internal version check:\n")
        print(yada::yada_version())
} else {
        cat("\n(yada_version() not exported — package is still loaded OK)\n")
}

#### MCP Vignette template (Linux paths) --------------------------------------

rm(list = ls())  # clear global environment

# Working directory (Linux path)
setwd("/data/gpfs/home/jgalimanyskupham/dissertation/test")
# If you ever need a portable path, consider:
# setwd(file.path(Sys.getenv("HOME"), "dissertation", "Pronghorn", "test"))

# Pick cores from SLURM if available, else fallback to (all - 1)
ncores <- suppressWarnings(as.integer(Sys.getenv("SLURM_CPUS_PER_TASK")))
if (is.na(ncores) || ncores < 1L) {
        ncores <- max(1L, parallel::detectCores(logical = TRUE) - 1L)
}

# Avoid each worker spawning its own BLAS threads (oversubscription)
Sys.setenv(OMP_NUM_THREADS = "1",
           OPENBLAS_NUM_THREADS = "1",
           MKL_NUM_THREADS = "1")

# Register doParallel backend
doParallel::registerDoParallel(cores = ncores)
# ... run your foreach code ...
doParallel::stopImplicitCluster()  # call when you're done


#####################################
##
##         R Script TEMPLATE
##    for running the MCP_Vignette
##      code using your own data
##
#####################################

## NOTE: This code starts at STEP 1: Initial Steps for the MCP and assumes 
## that the R package `yada` and other package dependencies are already 
## installed and that the data folder contains the data file and var_info file.

## Any line commented with CHANGE ME can have the contents (anything with the 
## parentheses) or numbers changed by the user

## FOR MORE INFORMATION: Consult the MCP_Vignette at 
## [https://www.rpubs.com/elainechu/mcp_vignette] for detailed descriptions 
## of each step and function used in this pipeline.
# 

# install.packages("devtools")  # install devtools package, if needed
# devtools::install_github("MichaelHoltonPrice/yada")  # install yada
# devtools::install_github("MichaelHoltonPrice/yada", ref="dev")
# devtools::install_github("eehh-stanford/yada")
# rm(list=ls())  # clear global environment

# Set the working directory
# setwd("/data/gpfs/home/jgalimanyskupham/dissertation/Pronghorn/test")
# setwd("C:/Users/jgalimanyskupham/Documents/Pronghorn/test")  ## CHANGE ME

# library(devtools)


# # Load Libraries
# library(yada)
# library(doParallel)
# library(caret)

############### 1. Initial Steps for the MCP ###############

# Initialize parameters and start parallel processing
# registerDoParallel(cl=detectCores())  # use all cores for analyses CHANGE ME
data_dir <- "results"  # set the folder where all files are stored CHANGE ME
analysis_name <- "Stress"  # unique identifier for the present analysis CHANGE ME

# Load the var_info file
var_info <- load_var_info(var_info_file="data/var_info_Stress_test.csv")  # CHANGE ME


#check levels data first

# data <- read.csv("C:/Users/jgalimanyskupham/Documents/MCP_TA3-DRNNAGE-Stress_may2025/data/data.csv")
# str(data)


# Reformat the data used to train the algorithm
new_data <- reformat_mcp_data(data_file_path="data/data.csv",  # CHANGE ME
                              var_info=var_info,
                              save_file=T)


# #added JG
# library(mice)
# #impute dataframe
# impute_mixed_mice <- function(data, method = "pmm") {
#   # set.seed(seed)
#   imputed <- mice(data, method = method, m = 1, printFlag = FALSE)
#   complete(imputed)
# }
# 
# imputed_df <- impute_mixed_mice(new_data)
# any(is.na(imputed_df))
# 
# 
# new_data<-imputed_df
# head(new_data)  # check that columns are maintained and merged

############### 2. Generating Problem File(s) ###############

# Generate the Main Problem File
main_problem <- generate_main_problem(data_file=new_data,
                                      var_info=var_info)

# # Generate CV folds - SKIP IF USING AIC
# cv_problems <- generate_cv_problems(main_problem=main_problem,
#                                     K=4,  # CHANGE ME
#                                     seed=234227327)

# Save the Main Problem File
save_problem(data_dir=data_dir,
             analysis_name=analysis_name,
             problem=main_problem,
             is_folds=F)

# # Save the CV Problem Files - SKIP IF USING AIC
# save_problem(data_dir=data_dir,
#              analysis_name=analysis_name,
#              problem=cv_problems,
#              is_folds=T)  # Note that is_folds=T here

############### 3. Optimizing Univariate Models ###############

# Build Univariate Ordinal Problems
mean_specs_ord <- c(rep("pow_law_ord",2),rep("log_ord",2),rep("lin_ord",2))
noise_specs_ord <- rep(c("const","lin_pos_int"),3)

## add_folds=T if using CV, add_folds=F if using AIC
ord_prob_list <- build_univariate_ord_problems(data_dir=data_dir,
                                               analysis_name=analysis_name,
                                               mean_specs=mean_specs_ord,
                                               noise_specs=noise_specs_ord,
                                               add_folds=F)


# # # Build Univariate Continuous Problems
mean_specs_cont <- c(rep("pow_law",2))
noise_specs_cont <- c("const","lin_pos_int")
# # 
# # ## add_folds=T if using CV, add_folds=F if using AIC
# cont_prob_list <- build_univariate_cont_problems(data_dir=data_dir,
#                                                  analysis_name=analysis_name,
#                                                  mean_specs=mean_specs_cont,
#                                                  noise_specs=noise_specs_cont,
#                                                  add_folds=F)
# 
# # Solve Univariate Ordinal Problems
## Set up for reproducibility
base_seed <- 264528  # generated using random.org CHANGE ME
set.seed(base_seed)  # set seed for reproducibility
seed_vect <- sample.int(1000000, 
                        length(ord_prob_list), 
                        replace=F)  # vector of sampled numbers

ord_success <-
        foreach::foreach(i=1:length(ord_prob_list), .combine=cbind) %dopar% {
                yada::solve_ord_problem(data_dir=data_dir,
                                        analysis_name=analysis_name,
                                        ord_prob=ord_prob_list[[i]],
                                        anneal_seed=seed_vect[i])
        }

# # Solve Univariate Continuous Problems
# cont_success <-
#   foreach::foreach(i=1:length(cont_prob_list), .combine=cbind) %dopar% {
#     yada::solve_cont_problem(data_dir=data_dir,
#                              analysis_name=analysis_name,
#                              cont_prob=cont_prob_list[[i]])
#   }
# 


uni_files <- list.files(data_dir,"solutiony_")
length(uni_files)

############### 4. Univariate Model Selection ###############

# Build Ordinal and Continuous Model Vectors (aka models to be selected from)
ord_models <- build_model_vec(mean_models=unique(mean_specs_ord),
                              noise_models=unique(noise_specs_ord))

# JG: DO NOT ERASE THIS, NEEDED FOR CONT_MODELS TO WORK

cont_models <- build_model_vec(mean_models=unique(mean_specs_cont),
                               noise_models=unique(noise_specs_ord))

# Evaluate the Models (Model Selection)
# ??evaluate_univariate_models()

eval_data <- evaluate_univariate_models(data_dir=data_dir,
                                        analysis_name=analysis_name,
                                        eval_type="aic",
                                        ord_models=ord_models,
                                        cont_models=cont_models,
                                        cand_tol=0.05,  # CHANGE ME
                                        scale_exp_min=0.01,  # CHANGE ME
                                        beta2_max=5,  # CHANGE ME
                                        save_file=T)

# Write univariate model selection reports 
for(j in 1:length(eval_data$mod_select_ord)) {
        write_ordinal_report(data_dir=data_dir,
                             analysis_name=analysis_name,
                             j=j, line_width=200)
}




# for(k in 1:length(eval_data$mod_select_cont)) {
#   write_continuous_report(data_dir=data_dir,
#                           analysis_name=analysis_name,
#                           k=k, line_width=200)
# }

# Extract selected univariate model parameters into single object/file
best_params <- get_best_univariate_params(data_dir=data_dir,
                                          analysis_name=analysis_name,
                                          save_file=T)


############### 5. Optimize Multivariate Models ###############

# Generate the Main Conditionally Independent (cindep) multivariate model
cindep_model <- build_cindep_model(data_dir=data_dir,
                                   analysis_name=analysis_name,
                                   fold=NA,
                                   calc_se=T,
                                   allow_corner=T,
                                   remove_var=T,
                                   save_file=T)

# # Generate the cindep model Folds - SKIP IF USING AIC
# cindep_folds <- list()  # initialize empty list
# for (f in 1:4) {  # CHANGE ME if you have a different number of folds (K)
#   cindep_folds[[f]] <- build_cindep_model(data_dir=data_dir,
#                                           analysis_name=analysis_name,
#                                           fold=f,
#                                           calc_se=T,
#                                           allow_corner=T,
#                                           remove_var=T,
#                                           save_file=T)
# }

# Use cindep model specifications to initialize Conditionally Dependent (cdep)
# Model Specifications (mod_spec)
cdep_mod_spec <- cindep_model$mod_spec

# ## Define assumptions for among-variable dependence - CHANGE ME
J <- cdep_mod_spec$J  # number of ordinal variables
K <- cdep_mod_spec$K  # number of continuous variables
cdep_mod_spec$cdep_groups <- 1:(J+K)  # all variables are their own "group"

# THE FOLLOWING CODE IS DEMONSTRATION SPECIFIC, WHERE WE ARE DEFINING FOUR (4)
# GROUPS OF VARIABLES THAT WE ASSUME HAVE GREATER AMONG-GROUP CORRELATION.
# J <- cdep_mod_spec$J  # number of ordinal variables
# K <- cdep_mod_spec$K  # number of continuous variables
# 
# ind_cran <- which(endsWith(main_problem$var_names,"_cran"))  # EF variables
# ind_vert <- which(endsWith(main_problem$var_names,"_vert"))  # Oss variables
# ind_joint <- which(endsWith(main_problem$var_names,"_joint"))  # dental variables
# ind_inn <- which(endsWith(main_problem$var_names,"_inn"))  # dental variables
# 
# 
# cdep_groups <- rep(NA,J+K)  # initialize empty vector for all variables
# cdep_groups[ind_cran] <- 1  # all EF variables are in group 1
# cdep_groups[ind_vert] <- 2  # all Oss variables are in group 2
# cdep_groups[ind_joint] <- 3  # all dental variables are in group 3
# cdep_groups[ind_inn] <- 4  # all long bones are in group 4
# 
# cdep_mod_spec$cdep_groups <- cdep_groups  # add cdep_groups to mod_spec

## Define the model as conditionally dependent
cdep_mod_spec$cdep_spec <- "dep"

# Initialize optimization progress and cdep multivariate model final file paths
hjk_progress_file <- build_file_path(data_dir=data_dir,
                                     analysis_name=analysis_name,
                                     file_type="hjk_progress",
                                     fold=NA)  # CHANGE ME if using CV
cdep_save_file <- build_file_path(data_dir=data_dir,
                                  analysis_name=analysis_name,
                                  file_type="cdep_model",
                                  fold=NA)  # CHANGE ME if using CV

# Generate the Main Conditionally Dependent (cdep) multivariate model
cdep_model <- fit_multivariate(x=main_problem$x,
                               Y=main_problem$Y,
                               mod_spec=cdep_mod_spec,
                               cindep_model=cindep_model,
                               prog_file=hjk_progress_file,
                               save_file=cdep_save_file,
                               hjk_control=list(info=T))




# function (x, Y, mod_spec, cindep_model, prog_file = NA, save_file = NA, 
#           hjk_control = list()) 
# {
#   
#   x=main_problem$x
#   Y=main_problem$Y
#   mod_spec=cdep_mod_spec
#   cindep_model=cindep_model
#   prog_file=hjk_progress_file
#   save_file=cdep_save_file
#   hjk_control=list(info=T)
#   
#   if (!is.na(prog_file)) {
#     if (file.exists(prog_file)) {
#       print("prog_file already exists, starting from previous run")
#     }
#   }
#   calc_data = prep_for_neg_log_lik_multivariate(x, Y, mod_spec, 
#                                                 remove_log_ord = TRUE)
#   tf_cat_vect = get_multivariate_transform_categories(mod_spec)
#   if (!file.exists(prog_file)) {
#     th_y_bar0 <- cindep_model$th_y_bar
#     th_y_bar_scale <- cindep_model$th_y_bar_se
#     Nz <- get_z_length(mod_spec)
#     th_y_bar0 <- c(th_y_bar0, rep(0, Nz))
#     th_y_bar_scale <- c(th_y_bar_scale, rep(median(th_y_bar_scale), 
#                                             Nz))
#     param0 <- rep(0, length(th_y_bar0))
#     leg <- 1
#   }
#   else {
#     n <- 1
#     split_file_list <- strsplit(prog_file, "/|\\.")
#     data_dir <- split_file_list[[1]][1]
#     file_name <- split_file_list[[1]][2]
#     prog_file_vec <- list.files(data_dir, file_name)
#     if (length(grep("leg", prog_file_vec)) > 0) {
#       max_leg <- max(grep("leg", prog_file_vec))
#       prog_file0 <- readRDS(paste0(data_dir, "/", 
#                                    file_name, "_leg", max_leg, ".rds"))
#     }
#     else {
#       max_leg <- 1
#       prog_file0 <- readRDS(prog_file)
#     }
#     leg <- n + max_leg
#     param0 <- prog_file0$param_best
#     th_y_bar0 <- prog_file0$th_y_bar0
#     th_y_bar_scale <- prog_file0$th_y_bar_scale
#     prog_file <- paste0(data_dir, "/", file_name, "_leg", 
#                         leg, ".rds")
#   }
#   hjk_output <- dfoptim::hjk(param0, hjk_nll_wrapper, control = hjk_control, 
#                              th_y_bar0 = th_y_bar0, th_y_bar_scale = th_y_bar_scale, 
#                              calc_data = calc_data, tf_cat_vect = tf_cat_vect, save_file = prog_file)
#   th_y_bar <- th_y_bar0 + hjk_output$par * th_y_bar_scale
#   th_y <- param_unconstr_to_constr(th_y_bar, tf_cat_vect)
#   output <- list(th_y = th_y, th_y_bar = th_y_bar, hjk_output = hjk_output, 
#                  mod_spec = mod_spec, leg = leg)
#   if ("removed_vars" %in% names(cindep_model)) {
#     output <- append(output, list(removed_vars = cindep_model$removed_vars))
#   }
#   if (!is.na(save_file)) {
#     saveRDS(output, save_file)
#   }
#   return(output)
# }
# 






############### 6. Multivariate Model Selection ###############
evaluate_multivariate_models(data_dir=data_dir,
                             analysis_name=analysis_name,
                             eval_type="aic")  # CHANGE ME if using CV


############### 7. Getting Results ###############

# Calculate prior distribution for the output variable, x
th_x <- calc_x_prior(data_dir=data_dir,
                     analysis_name=analysis_name,
                     prior_type="weibull",
                     offset=0.002,  # CHANGE ME
                     seed=895131,  # CHANGE ME
                     fold=NA,  # CHANGE ME if using CV
                     save_file=T)

# Load the "best" (selected) univariate model for FDL
fdl_model <- load_best_univariate_model(data_dir=data_dir,
                                        analysis_name=analysis_name,
                                        var_name="ACT01_inn",  # CHANGE ME
                                        fold=NA,  # CHANGE ME you want CV model
                                        load_data=F)

# Calculate the posterior distribution of the output variable, x - Univariate
## Extract a single variable value, FDL, from the reformatted data, where
## observations are represented as rows, not columns
n <- 165
y <- new_data[n, "ACT01_inn"]

fdl_post <- calc_x_posterior(y=y,
                             th_x=th_x,
                             model=fdl_model,
                             xcalc=seq(0,100,by=0.01),  # CHANGE ME
                             normalize=T,
                             seed=NA)

# Calculate the posterior distribution of the output variable, x - Multivariate
y <- main_problem$Y[,n] 

## Load cdep_model if you did not optimize during the same session
cdep_model <- readRDS(build_file_path(data_dir=data_dir,
                                      analysis_name=analysis_name,
                                      file_type="cdep_model"))

## Calculate the posterior probability distribution
cdep_post <- calc_x_posterior(y=y,
                              th_x=th_x,
                              model=cdep_model,
                              xcalc=seq(0,100,by=0.01),  # CHANGE ME
                              normalize=T,
                              seed=NA)












############### 78. Reporting Results ###############

# Extract the measures of central tendency (mean, median, mode) and 
# 95th and 99th intervals from the posterior distribution of the
# output variable, x

# ## Univariate: 
# fdl_analyze <- analyze_x_posterior(xv=fdl_post$x,
#                                    fv=fdl_post$density,
#                                    ci_type="hdi",  # CHAGE ME if using quantiles
#                                    xknown=new_data[n,"agey"])  # CHANGE ME if 
# # age is unknown
# 
# ## Multivariate:
# cdep_analyze <- analyze_x_posterior(xv=cdep_post$x,
#                                     fv=cdep_post$density,
#                                     ci_type="quantiles",  # CHANGE ME if using hdi
#                                     xknown=NA)  # CHANGE ME if age is known
# 
# # Generate a test sample - SKIP IF YOU HAVE SEPARATE TRAINGING/TEST SAMPLES
# og_data <- read.csv("data/navegaDATA.csv")  # load original ("og") data CHANGE ME
# 
# set.seed(2022)  # set seed for replication
# test_idx <- sample(1:nrow(og_data), size=100, replace=F)  # sample 5 data rows CHANGE ME
# sub_data <- og_data[test_idx,]  # extract the sampled rows
# write.csv(sub_data, "data/test_sample.csv", row.names=F)  # save data CHANGE ME
# test_samp <- reformat_mcp_data("data/test_sample.csv",var_info)
# 
# # Reformat test sample
# test_samp <- reformat_mcp_data("data/test_sample.csv", var_info)  #CHANGE ME
# head(test_samp)
# 
# # Calculate posterior distribution of output variable, x, for multiple entries
# 
# ## Univariate:
# univariate_batch_calc(data_dir=data_dir,
#                       analysis_name=analysis_name,
#                       test_samp=test_samp, 
#                       demo_cols=1,  # CHANGE ME
#                       input_cols=2:ncol(test_samp),  # CHANGE ME
#                       ci_type="hdi",  # CHANGE ME if using quantiles 
#                       th_x=th_x,  
#                       xcalc=seq(0,100,by=0.01),  # CHANGE ME for different range
#                       seed=NA, save_file=T)
# 
# ## Multivariate:
# multivariate_batch_calc(data_dir=data_dir,
#                         analysis_name=analysis_name,
#                         test_samp=test_samp,
#                         demo_cols=1,  # CHANGE ME
#                         model_type="cdep",  # CHANGE ME for "cindep" model
#                         ci_type="hdi",  # CHANGE ME if using quantiles
#                         th_x=th_x, 
#                         xcalc=seq(0,100,by=0.01),  # CHANGE ME for different range
#                         seed=NA, save_file=T)

# # Generate Ordinal Univariate Model Credible Interval Table
# max_M1_df <- generate_ord_ci(data_dir=data_dir,
#                              analysis_name=analysis_name,
#                              var_name="CRS01",  # CHANGE ME for new variable
#                              th_x=th_x,
#                              point_est="xmode",  # CHANGE ME for xmean or xmed
#                              ci_type="hdi",  # CHANGE ME if using quantiles
#                              xcalc=seq(0,100,by=0.01),  # CHANGE ME for different range
#                              save_file=T)
# 
# # Visualizations
# 
# ## Ordinal Posterior Distributions by Stage - Point and Credible Interval
# ggplot(max_M1_df) + 
#         geom_errorbar(aes(x=ord_stage, ymin=lower95,   # factor stages
#                           ymax=upper95, color=factor(ord_stage))) +  # color by stage
#         geom_point(aes(x=ord_stage, y=point_est, 
#                        color=factor(ord_stage))) +  # point estimate by stage
#         scale_x_continuous(breaks=c(0:11), labels=c(1:12)) +  # add ticks on x-axis at each stage
#         labs(x="Ordinal Stage", y="Age [years]", title="Maxillary M1") +  # labels
#         theme_bw() +  # black and white plot space
#         theme(legend.position="none")  # remove legend
# 
# ## Ordinal Posterior Distributions by Stage - Point and Credible Interval
# ### 1. Load the univariate model for HME_EF
# hme_model <- load_best_univariate_model(data_dir=data_dir,
#                                         analysis_name=analysis_name,
#                                         var_name="CRS01",  # CHANGE ME for different variable
#                                         fold=NA, load_data=F)
# 
# ### 2. Extract unique stages from lowest to highest
# hme_stages <- sort(unique(new_data$HME_EF))
# 
# ### 3. Initialize an empty data frame with column names: x, density, stage
# hme_post_df <- data.frame(x=NA,density=NA,stage=NA)
# 
# ### 4. Loop through each unique stage
# for(stage in 1:length(hme_stages)) {
#         df0 <- matrix(data=NA, ncol=3, nrow=length(seq(0,100,by=0.01)))  # CHANGE for different range
#         hme_post <- calc_x_posterior(y=hme_stages[stage],
#                                      th_x=th_x,
#                                      model=hme_model,  # CHANGE ME for different model
#                                      xcalc=seq(0,100,by=0.01),  # CHANGE ME for different range
#                                      normalize=T)
#         df0 <- data.frame(x=hme_post$x,
#                           density=hme_post$density,
#                           stage=rep(hme_stages[stage],length(hme_post$x)))
#         
#         hme_post_df <- rbind(hme_post_df,df0)
# }
# 
# ### Post-processing step
# hme_post_df <- hme_post_df[-1,]  # remove first row of all NAs
# head(hme_post_df)  # inspect top 6 rows
# hme_post_df$stage <- recode(hme_post_df$stage,
#                             "0"="0",
#                             "1"="1",
#                             "2"="12",
#                             "3"="2",
#                             "4"="23",
#                             "5"="3",
#                             "6"="4")  # recode stages to original scores
# unique(hme_post_df$stage)  # check that the recoding was done correctly
# 
# ### Plot
# ggplot(hme_post_df) + 
#         geom_area(aes(x=x, y=density, fill=factor(stage)), 
#                   color="black", alpha=0.5) +   # fills space under line
#         labs(x="Age [years]", y="Density", fill="Stage") +  # sets the labels
#         theme_bw() +  # uses black and white theme
#         theme(legend.position="none") +  # removes legend
#         facet_wrap(~stage, scales="free_y")   # facets by stage, free y-axis
# 
# ## Point and Credible Intervals for Predictions - Univariate and/or Multivariate
# multi_pred <- read.csv("results/cdep_model_US_test_predictions.csv")
# 
# ggplot(multi_pred) + 
#         geom_errorbar(aes(x=agey, ymin=lower95, ymax=upper95)) + 
#         geom_point(aes(x=agey, y=xmode)) + 
#         geom_abline(slope=1, intercept=0, color="red", linetype="dashed") + 
#         labs(x="Known Age [years]", y="Predicted Age [years]") + 
#         theme_bw()
# 
