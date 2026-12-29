; ModuleID = 'TVMMod'
source_filename = "TVMMod"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-linux-gnu"

%0 = type { double }

@__tvm_module_ctx = linkonce dllexport local_unnamed_addr global i8* null, align 8
@__TVMFuncCall = linkonce dllexport local_unnamed_addr global i32 (i8*, %0*, i32*, i32, %0*, i32*)* null, align 8
@__TVMBackendGetFuncFromEnv = linkonce dllexport local_unnamed_addr global i32 (i8*, i8*, i8**)* null, align 8
@__TVMAPISetLastError = linkonce dllexport local_unnamed_addr global void (i8*)* null, align 8
@.str = private constant [64 x i8] c"Assert fail: num_args == 4, __vmtir__main: num_args should be 4\00", align 1
@.str.1 = private constant [82 x i8] c"Assert fail: not T.isnullptr(args), __vmtir__main: TVMValue* arg pointer was NULL\00", align 1
@.str.2 = private constant [84 x i8] c"Assert fail: not T.isnullptr(arg_type_ids), __vmtir__main: int* type_codes was NULL\00", align 1
@.str.3 = private constant [139 x i8] c"Assert fail: ctx_ptr_code == 3 or ctx_ptr_code == 13 or ctx_ptr_code == 7 or ctx_ptr_code == 4, __vmtir__main: Expect arg[0] to be pointer\00", align 1
@.str.4 = private constant [115 x i8] c"Assert fail: r_code == 3 or r_code == 13 or r_code == 7 or r_code == 4, __vmtir__main: Expect arg[1] to be pointer\00", align 1
@.str.5 = private constant [115 x i8] c"Assert fail: c_code == 3 or c_code == 13 or c_code == 7 or c_code == 4, __vmtir__main: Expect arg[2] to be pointer\00", align 1
@.str.6 = private constant [115 x i8] c"Assert fail: f_code == 3 or f_code == 13 or f_code == 7 or f_code == 4, __vmtir__main: Expect arg[3] to be pointer\00", align 1
@.tvm_func.vm.builtin.check_tensor_info = internal unnamed_addr global i8* null, align 8
@.str.7 = private constant [29 x i8] c"vm.builtin.check_tensor_info\00", align 1
@.tvm_func.vm.builtin.match_shape = internal unnamed_addr global i8* null, align 8
@.str.8 = private constant [23 x i8] c"vm.builtin.match_shape\00", align 1
@.tvm_func.vm.builtin.alloc_storage = internal unnamed_addr global i8* null, align 8
@.str.9 = private constant [25 x i8] c"vm.builtin.alloc_storage\00", align 1
@.tvm_func.vm.builtin.alloc_tensor = internal unnamed_addr global i8* null, align 8
@.str.10 = private constant [24 x i8] c"vm.builtin.alloc_tensor\00", align 1
@.tvm_func.vm.builtin.null_value = internal unnamed_addr global i8* null, align 8
@.str.11 = private constant [22 x i8] c"vm.builtin.null_value\00", align 1
@.tvm_func.vm.builtin.make_tuple = internal unnamed_addr global i8* null, align 8
@.str.12 = private constant [22 x i8] c"vm.builtin.make_tuple\00", align 1
@.tvm_func.vm.builtin.copy = internal unnamed_addr global i8* null, align 8
@.str.13 = private constant [16 x i8] c"vm.builtin.copy\00", align 1
@.str.14 = private constant [54 x i8] c"Assert fail: num_args == 3, add: num_args should be 3\00", align 1
@.str.15 = private constant [72 x i8] c"Assert fail: not T.isnullptr(args), add: TVMValue* arg pointer was NULL\00", align 1
@.str.16 = private constant [74 x i8] c"Assert fail: not T.isnullptr(arg_type_ids), add: int* type_codes was NULL\00", align 1
@.str.17 = private constant [121 x i8] c"Assert fail: var_c_code == 3 or var_c_code == 13 or var_c_code == 7 or var_c_code == 4, add: Expect arg[0] to be pointer\00", align 1
@.str.18 = private constant [121 x i8] c"Assert fail: var_b_code == 3 or var_b_code == 13 or var_b_code == 7 or var_b_code == 4, add: Expect arg[1] to be pointer\00", align 1
@.str.19 = private constant [137 x i8] c"Assert fail: var_T_add_code == 3 or var_T_add_code == 13 or var_T_add_code == 7 or var_T_add_code == 4, add: Expect arg[2] to be pointer\00", align 1
@.str.20 = private constant [94 x i8] c"Assert fail: not T.isnullptr(var_c), add.var_c is expected to have non-NULL DLTensor* pointer\00", align 1
@.str.21 = private constant [96 x i8] c"Assert fail: 2 == T.tvm_struct_get(var_c, 0, 4, \22int32\22), add.var_c.ndim is expected to equal 2\00", align 1
@.str.22 = private constant [94 x i8] c"Assert fail: not T.isnullptr(var_b), add.var_b is expected to have non-NULL DLTensor* pointer\00", align 1
@.str.23 = private constant [96 x i8] c"Assert fail: 1 == T.tvm_struct_get(var_b, 0, 4, \22int32\22), add.var_b.ndim is expected to equal 1\00", align 1
@.str.24 = private constant [102 x i8] c"Assert fail: not T.isnullptr(var_T_add), add.var_T_add is expected to have non-NULL DLTensor* pointer\00", align 1
@.str.25 = private constant [104 x i8] c"Assert fail: 2 == T.tvm_struct_get(var_T_add, 0, 4, \22int32\22), add.var_T_add.ndim is expected to equal 2\00", align 1
@.str.26 = private constant [226 x i8] c"Assert fail: T.tvm_struct_get(var_c, 0, 5, \22uint8\22) == T.uint8(2) and T.tvm_struct_get(var_c, 0, 6, \22uint8\22) == T.uint8(32) and T.tvm_struct_get(var_c, 0, 7, \22uint16\22) == T.uint16(1), add.var_c.dtype is expected to be float32\00", align 1
@.str.27 = private constant [139 x i8] c"Assert fail: add_var_c_shape[0] == T.int64(2), Argument add.var_c.shape[0] has an unsatisfied constraint: T.int64(2) == add_var_c_shape[0]\00", align 1
@.str.28 = private constant [139 x i8] c"Assert fail: add_var_c_shape[1] == T.int64(2), Argument add.var_c.shape[1] has an unsatisfied constraint: T.int64(2) == add_var_c_shape[1]\00", align 1
@.str.29 = private constant [136 x i8] c"Assert fail: T.int64(1) == add_var_c_strides[1] and T.int64(2) == add_var_c_strides[0], add.var_c.strides: expected to be compact array\00", align 1
@.str.30 = private constant [186 x i8] c"Assert fail: T.uint64(0) == T.tvm_struct_get(var_c, 0, 8, \22uint64\22), Argument add.var_c.byte_offset has an unsatisfied constraint: T.uint64(0) == T.tvm_struct_get(var_c, 0, 8, \22uint64\22)\00", align 1
@.str.31 = private constant [166 x i8] c"Assert fail: T.tvm_struct_get(var_c, 0, 10, \22int32\22) == 1, Argument add.var_c.device_type has an unsatisfied constraint: 1 == T.tvm_struct_get(var_c, 0, 10, \22int32\22)\00", align 1
@.str.32 = private constant [85 x i8] c"Assert fail: not T.isnullptr(c), add.var_c is expected to have non-NULL data pointer\00", align 1
@.str.33 = private constant [226 x i8] c"Assert fail: T.tvm_struct_get(var_b, 0, 5, \22uint8\22) == T.uint8(2) and T.tvm_struct_get(var_b, 0, 6, \22uint8\22) == T.uint8(32) and T.tvm_struct_get(var_b, 0, 7, \22uint16\22) == T.uint16(1), add.var_b.dtype is expected to be float32\00", align 1
@.str.34 = private constant [139 x i8] c"Assert fail: add_var_b_shape[0] == T.int64(2), Argument add.var_b.shape[0] has an unsatisfied constraint: T.int64(2) == add_var_b_shape[0]\00", align 1
@.str.35 = private constant [97 x i8] c"Assert fail: T.int64(1) == add_var_b_strides[0], add.var_b.strides: expected to be compact array\00", align 1
@.str.36 = private constant [186 x i8] c"Assert fail: T.uint64(0) == T.tvm_struct_get(var_b, 0, 8, \22uint64\22), Argument add.var_b.byte_offset has an unsatisfied constraint: T.uint64(0) == T.tvm_struct_get(var_b, 0, 8, \22uint64\22)\00", align 1
@.str.37 = private constant [166 x i8] c"Assert fail: T.tvm_struct_get(var_b, 0, 10, \22int32\22) == 1, Argument add.var_b.device_type has an unsatisfied constraint: 1 == T.tvm_struct_get(var_b, 0, 10, \22int32\22)\00", align 1
@.str.38 = private constant [172 x i8] c"Assert fail: dev_id == T.tvm_struct_get(var_b, 0, 9, \22int32\22), Argument add.var_b.device_id has an unsatisfied constraint: dev_id == T.tvm_struct_get(var_b, 0, 9, \22int32\22)\00", align 1
@.str.39 = private constant [85 x i8] c"Assert fail: not T.isnullptr(b), add.var_b is expected to have non-NULL data pointer\00", align 1
@.str.40 = private constant [242 x i8] c"Assert fail: T.tvm_struct_get(var_T_add, 0, 5, \22uint8\22) == T.uint8(2) and T.tvm_struct_get(var_T_add, 0, 6, \22uint8\22) == T.uint8(32) and T.tvm_struct_get(var_T_add, 0, 7, \22uint16\22) == T.uint16(1), add.var_T_add.dtype is expected to be float32\00", align 1
@.str.41 = private constant [151 x i8] c"Assert fail: add_var_T_add_shape[0] == T.int64(2), Argument add.var_T_add.shape[0] has an unsatisfied constraint: T.int64(2) == add_var_T_add_shape[0]\00", align 1
@.str.42 = private constant [151 x i8] c"Assert fail: add_var_T_add_shape[1] == T.int64(2), Argument add.var_T_add.shape[1] has an unsatisfied constraint: T.int64(2) == add_var_T_add_shape[1]\00", align 1
@.str.43 = private constant [148 x i8] c"Assert fail: T.int64(1) == add_var_T_add_strides[1] and T.int64(2) == add_var_T_add_strides[0], add.var_T_add.strides: expected to be compact array\00", align 1
@.str.44 = private constant [198 x i8] c"Assert fail: T.uint64(0) == T.tvm_struct_get(var_T_add, 0, 8, \22uint64\22), Argument add.var_T_add.byte_offset has an unsatisfied constraint: T.uint64(0) == T.tvm_struct_get(var_T_add, 0, 8, \22uint64\22)\00", align 1
@.str.45 = private constant [178 x i8] c"Assert fail: T.tvm_struct_get(var_T_add, 0, 10, \22int32\22) == 1, Argument add.var_T_add.device_type has an unsatisfied constraint: 1 == T.tvm_struct_get(var_T_add, 0, 10, \22int32\22)\00", align 1
@.str.46 = private constant [184 x i8] c"Assert fail: dev_id == T.tvm_struct_get(var_T_add, 0, 9, \22int32\22), Argument add.var_T_add.device_id has an unsatisfied constraint: dev_id == T.tvm_struct_get(var_T_add, 0, 9, \22int32\22)\00", align 1
@.str.47 = private constant [93 x i8] c"Assert fail: not T.isnullptr(T_add), add.var_T_add is expected to have non-NULL data pointer\00", align 1
@.str.48 = private constant [57 x i8] c"Assert fail: num_args == 3, matmul: num_args should be 3\00", align 1
@.str.49 = private constant [75 x i8] c"Assert fail: not T.isnullptr(args), matmul: TVMValue* arg pointer was NULL\00", align 1
@.str.50 = private constant [77 x i8] c"Assert fail: not T.isnullptr(arg_type_ids), matmul: int* type_codes was NULL\00", align 1
@.str.51 = private constant [124 x i8] c"Assert fail: var_x_code == 3 or var_x_code == 13 or var_x_code == 7 or var_x_code == 4, matmul: Expect arg[0] to be pointer\00", align 1
@.str.52 = private constant [124 x i8] c"Assert fail: var_w_code == 3 or var_w_code == 13 or var_w_code == 7 or var_w_code == 4, matmul: Expect arg[1] to be pointer\00", align 1
@.str.53 = private constant [144 x i8] c"Assert fail: var_matmul_code == 3 or var_matmul_code == 13 or var_matmul_code == 7 or var_matmul_code == 4, matmul: Expect arg[2] to be pointer\00", align 1
@.str.54 = private constant [97 x i8] c"Assert fail: not T.isnullptr(var_x), matmul.var_x is expected to have non-NULL DLTensor* pointer\00", align 1
@.str.55 = private constant [99 x i8] c"Assert fail: 2 == T.tvm_struct_get(var_x, 0, 4, \22int32\22), matmul.var_x.ndim is expected to equal 2\00", align 1
@.str.56 = private constant [97 x i8] c"Assert fail: not T.isnullptr(var_w), matmul.var_w is expected to have non-NULL DLTensor* pointer\00", align 1
@.str.57 = private constant [99 x i8] c"Assert fail: 2 == T.tvm_struct_get(var_w, 0, 4, \22int32\22), matmul.var_w.ndim is expected to equal 2\00", align 1
@.str.58 = private constant [107 x i8] c"Assert fail: not T.isnullptr(var_matmul), matmul.var_matmul is expected to have non-NULL DLTensor* pointer\00", align 1
@.str.59 = private constant [109 x i8] c"Assert fail: 2 == T.tvm_struct_get(var_matmul, 0, 4, \22int32\22), matmul.var_matmul.ndim is expected to equal 2\00", align 1
@.str.60 = private constant [229 x i8] c"Assert fail: T.tvm_struct_get(var_x, 0, 5, \22uint8\22) == T.uint8(2) and T.tvm_struct_get(var_x, 0, 6, \22uint8\22) == T.uint8(32) and T.tvm_struct_get(var_x, 0, 7, \22uint16\22) == T.uint16(1), matmul.var_x.dtype is expected to be float32\00", align 1
@.str.61 = private constant [148 x i8] c"Assert fail: matmul_var_x_shape[0] == T.int64(2), Argument matmul.var_x.shape[0] has an unsatisfied constraint: T.int64(2) == matmul_var_x_shape[0]\00", align 1
@.str.62 = private constant [148 x i8] c"Assert fail: matmul_var_x_shape[1] == T.int64(3), Argument matmul.var_x.shape[1] has an unsatisfied constraint: T.int64(3) == matmul_var_x_shape[1]\00", align 1
@.str.63 = private constant [145 x i8] c"Assert fail: T.int64(1) == matmul_var_x_strides[1] and T.int64(3) == matmul_var_x_strides[0], matmul.var_x.strides: expected to be compact array\00", align 1
@.str.64 = private constant [189 x i8] c"Assert fail: T.uint64(0) == T.tvm_struct_get(var_x, 0, 8, \22uint64\22), Argument matmul.var_x.byte_offset has an unsatisfied constraint: T.uint64(0) == T.tvm_struct_get(var_x, 0, 8, \22uint64\22)\00", align 1
@.str.65 = private constant [169 x i8] c"Assert fail: T.tvm_struct_get(var_x, 0, 10, \22int32\22) == 1, Argument matmul.var_x.device_type has an unsatisfied constraint: 1 == T.tvm_struct_get(var_x, 0, 10, \22int32\22)\00", align 1
@.str.66 = private constant [88 x i8] c"Assert fail: not T.isnullptr(x), matmul.var_x is expected to have non-NULL data pointer\00", align 1
@.str.67 = private constant [229 x i8] c"Assert fail: T.tvm_struct_get(var_w, 0, 5, \22uint8\22) == T.uint8(2) and T.tvm_struct_get(var_w, 0, 6, \22uint8\22) == T.uint8(32) and T.tvm_struct_get(var_w, 0, 7, \22uint16\22) == T.uint16(1), matmul.var_w.dtype is expected to be float32\00", align 1
@.str.68 = private constant [148 x i8] c"Assert fail: matmul_var_w_shape[0] == T.int64(3), Argument matmul.var_w.shape[0] has an unsatisfied constraint: T.int64(3) == matmul_var_w_shape[0]\00", align 1
@.str.69 = private constant [148 x i8] c"Assert fail: matmul_var_w_shape[1] == T.int64(2), Argument matmul.var_w.shape[1] has an unsatisfied constraint: T.int64(2) == matmul_var_w_shape[1]\00", align 1
@.str.70 = private constant [145 x i8] c"Assert fail: T.int64(1) == matmul_var_w_strides[1] and T.int64(2) == matmul_var_w_strides[0], matmul.var_w.strides: expected to be compact array\00", align 1
@.str.71 = private constant [189 x i8] c"Assert fail: T.uint64(0) == T.tvm_struct_get(var_w, 0, 8, \22uint64\22), Argument matmul.var_w.byte_offset has an unsatisfied constraint: T.uint64(0) == T.tvm_struct_get(var_w, 0, 8, \22uint64\22)\00", align 1
@.str.72 = private constant [169 x i8] c"Assert fail: T.tvm_struct_get(var_w, 0, 10, \22int32\22) == 1, Argument matmul.var_w.device_type has an unsatisfied constraint: 1 == T.tvm_struct_get(var_w, 0, 10, \22int32\22)\00", align 1
@.str.73 = private constant [175 x i8] c"Assert fail: dev_id == T.tvm_struct_get(var_w, 0, 9, \22int32\22), Argument matmul.var_w.device_id has an unsatisfied constraint: dev_id == T.tvm_struct_get(var_w, 0, 9, \22int32\22)\00", align 1
@.str.74 = private constant [88 x i8] c"Assert fail: not T.isnullptr(w), matmul.var_w is expected to have non-NULL data pointer\00", align 1
@.str.75 = private constant [249 x i8] c"Assert fail: T.tvm_struct_get(var_matmul, 0, 5, \22uint8\22) == T.uint8(2) and T.tvm_struct_get(var_matmul, 0, 6, \22uint8\22) == T.uint8(32) and T.tvm_struct_get(var_matmul, 0, 7, \22uint16\22) == T.uint16(1), matmul.var_matmul.dtype is expected to be float32\00", align 1
@.str.76 = private constant [163 x i8] c"Assert fail: matmul_var_matmul_shape[0] == T.int64(2), Argument matmul.var_matmul.shape[0] has an unsatisfied constraint: T.int64(2) == matmul_var_matmul_shape[0]\00", align 1
@.str.77 = private constant [163 x i8] c"Assert fail: matmul_var_matmul_shape[1] == T.int64(2), Argument matmul.var_matmul.shape[1] has an unsatisfied constraint: T.int64(2) == matmul_var_matmul_shape[1]\00", align 1
@.str.78 = private constant [160 x i8] c"Assert fail: T.int64(1) == matmul_var_matmul_strides[1] and T.int64(2) == matmul_var_matmul_strides[0], matmul.var_matmul.strides: expected to be compact array\00", align 1
@.str.79 = private constant [204 x i8] c"Assert fail: T.uint64(0) == T.tvm_struct_get(var_matmul, 0, 8, \22uint64\22), Argument matmul.var_matmul.byte_offset has an unsatisfied constraint: T.uint64(0) == T.tvm_struct_get(var_matmul, 0, 8, \22uint64\22)\00", align 1
@.str.80 = private constant [184 x i8] c"Assert fail: T.tvm_struct_get(var_matmul, 0, 10, \22int32\22) == 1, Argument matmul.var_matmul.device_type has an unsatisfied constraint: 1 == T.tvm_struct_get(var_matmul, 0, 10, \22int32\22)\00", align 1
@.str.81 = private constant [190 x i8] c"Assert fail: dev_id == T.tvm_struct_get(var_matmul, 0, 9, \22int32\22), Argument matmul.var_matmul.device_id has an unsatisfied constraint: dev_id == T.tvm_struct_get(var_matmul, 0, 9, \22int32\22)\00", align 1
@.str.82 = private constant [98 x i8] c"Assert fail: not T.isnullptr(matmul), matmul.var_matmul is expected to have non-NULL data pointer\00", align 1
@.str.83 = private constant [55 x i8] c"Assert fail: num_args == 2, relu: num_args should be 2\00", align 1
@.str.84 = private constant [73 x i8] c"Assert fail: not T.isnullptr(args), relu: TVMValue* arg pointer was NULL\00", align 1
@.str.85 = private constant [75 x i8] c"Assert fail: not T.isnullptr(arg_type_ids), relu: int* type_codes was NULL\00", align 1
@.str.86 = private constant [130 x i8] c"Assert fail: var_gv1_code == 3 or var_gv1_code == 13 or var_gv1_code == 7 or var_gv1_code == 4, relu: Expect arg[0] to be pointer\00", align 1
@.str.87 = private constant [146 x i8] c"Assert fail: var_compute_code == 3 or var_compute_code == 13 or var_compute_code == 7 or var_compute_code == 4, relu: Expect arg[1] to be pointer\00", align 1
@.str.88 = private constant [99 x i8] c"Assert fail: not T.isnullptr(var_gv1), relu.var_gv1 is expected to have non-NULL DLTensor* pointer\00", align 1
@.str.89 = private constant [101 x i8] c"Assert fail: 2 == T.tvm_struct_get(var_gv1, 0, 4, \22int32\22), relu.var_gv1.ndim is expected to equal 2\00", align 1
@.str.90 = private constant [107 x i8] c"Assert fail: not T.isnullptr(var_compute), relu.var_compute is expected to have non-NULL DLTensor* pointer\00", align 1
@.str.91 = private constant [109 x i8] c"Assert fail: 2 == T.tvm_struct_get(var_compute, 0, 4, \22int32\22), relu.var_compute.ndim is expected to equal 2\00", align 1
@.str.92 = private constant [235 x i8] c"Assert fail: T.tvm_struct_get(var_gv1, 0, 5, \22uint8\22) == T.uint8(2) and T.tvm_struct_get(var_gv1, 0, 6, \22uint8\22) == T.uint8(32) and T.tvm_struct_get(var_gv1, 0, 7, \22uint16\22) == T.uint16(1), relu.var_gv1.dtype is expected to be float32\00", align 1
@.str.93 = private constant [148 x i8] c"Assert fail: relu_var_gv1_shape[0] == T.int64(2), Argument relu.var_gv1.shape[0] has an unsatisfied constraint: T.int64(2) == relu_var_gv1_shape[0]\00", align 1
@.str.94 = private constant [148 x i8] c"Assert fail: relu_var_gv1_shape[1] == T.int64(2), Argument relu.var_gv1.shape[1] has an unsatisfied constraint: T.int64(2) == relu_var_gv1_shape[1]\00", align 1
@.str.95 = private constant [145 x i8] c"Assert fail: T.int64(1) == relu_var_gv1_strides[1] and T.int64(2) == relu_var_gv1_strides[0], relu.var_gv1.strides: expected to be compact array\00", align 1
@.str.96 = private constant [193 x i8] c"Assert fail: T.uint64(0) == T.tvm_struct_get(var_gv1, 0, 8, \22uint64\22), Argument relu.var_gv1.byte_offset has an unsatisfied constraint: T.uint64(0) == T.tvm_struct_get(var_gv1, 0, 8, \22uint64\22)\00", align 1
@.str.97 = private constant [173 x i8] c"Assert fail: T.tvm_struct_get(var_gv1, 0, 10, \22int32\22) == 1, Argument relu.var_gv1.device_type has an unsatisfied constraint: 1 == T.tvm_struct_get(var_gv1, 0, 10, \22int32\22)\00", align 1
@.str.98 = private constant [90 x i8] c"Assert fail: not T.isnullptr(gv1), relu.var_gv1 is expected to have non-NULL data pointer\00", align 1
@.str.99 = private constant [251 x i8] c"Assert fail: T.tvm_struct_get(var_compute, 0, 5, \22uint8\22) == T.uint8(2) and T.tvm_struct_get(var_compute, 0, 6, \22uint8\22) == T.uint8(32) and T.tvm_struct_get(var_compute, 0, 7, \22uint16\22) == T.uint16(1), relu.var_compute.dtype is expected to be float32\00", align 1
@.str.100 = private constant [160 x i8] c"Assert fail: relu_var_compute_shape[0] == T.int64(2), Argument relu.var_compute.shape[0] has an unsatisfied constraint: T.int64(2) == relu_var_compute_shape[0]\00", align 1
@.str.101 = private constant [160 x i8] c"Assert fail: relu_var_compute_shape[1] == T.int64(2), Argument relu.var_compute.shape[1] has an unsatisfied constraint: T.int64(2) == relu_var_compute_shape[1]\00", align 1
@.str.102 = private constant [157 x i8] c"Assert fail: T.int64(1) == relu_var_compute_strides[1] and T.int64(2) == relu_var_compute_strides[0], relu.var_compute.strides: expected to be compact array\00", align 1
@.str.103 = private constant [205 x i8] c"Assert fail: T.uint64(0) == T.tvm_struct_get(var_compute, 0, 8, \22uint64\22), Argument relu.var_compute.byte_offset has an unsatisfied constraint: T.uint64(0) == T.tvm_struct_get(var_compute, 0, 8, \22uint64\22)\00", align 1
@.str.104 = private constant [185 x i8] c"Assert fail: T.tvm_struct_get(var_compute, 0, 10, \22int32\22) == 1, Argument relu.var_compute.device_type has an unsatisfied constraint: 1 == T.tvm_struct_get(var_compute, 0, 10, \22int32\22)\00", align 1
@.str.105 = private constant [191 x i8] c"Assert fail: dev_id == T.tvm_struct_get(var_compute, 0, 9, \22int32\22), Argument relu.var_compute.device_id has an unsatisfied constraint: dev_id == T.tvm_struct_get(var_compute, 0, 9, \22int32\22)\00", align 1
@.str.106 = private constant [98 x i8] c"Assert fail: not T.isnullptr(compute), relu.var_compute is expected to have non-NULL data pointer\00", align 1
@llvm.global_ctors = appending global [0 x { i32, void ()*, i8* }] zeroinitializer

define dllexport i32 @__vmtir__main(i8* noalias readonly %args, i32* noalias readonly %arg_type_ids, i32 %num_args, i8* noalias nocapture readnone %out_ret_value, i32* noalias nocapture readnone %out_ret_tcode, i8* noalias nocapture readnone %resource_handle) local_unnamed_addr #0 !dbg !5 {
entry:
  call void @llvm.dbg.value(metadata i8* %args, metadata !12, metadata !DIExpression()), !dbg !18
  call void @llvm.dbg.value(metadata i32* %arg_type_ids, metadata !13, metadata !DIExpression()), !dbg !18
  call void @llvm.dbg.value(metadata i32 %num_args, metadata !14, metadata !DIExpression()), !dbg !18
  call void @llvm.dbg.value(metadata i8* %out_ret_value, metadata !15, metadata !DIExpression()), !dbg !18
  call void @llvm.dbg.value(metadata i32* %out_ret_tcode, metadata !16, metadata !DIExpression()), !dbg !18
  call void @llvm.dbg.value(metadata i8* %resource_handle, metadata !17, metadata !DIExpression()), !dbg !18
  %stack_value_void_ptr13 = alloca [9 x %0], align 8, !dbg !18
  %stack_tcode14 = alloca [9 x i32], align 4, !dbg !18
  call void @llvm.dbg.declare(metadata i32* %stack_tcode14.sub, metadata !19, metadata !DIExpression()), !dbg !18
  call void @llvm.dbg.declare(metadata i32* %stack_tcode14.sub, metadata !19, metadata !DIExpression()), !dbg !18
  %stack_tcode14.sub = getelementptr inbounds [9 x i32], [9 x i32]* %stack_tcode14, i64 0, i64 0
  %stack_value = bitcast [9 x %0]* %stack_value_void_ptr13 to i8*, !dbg !18
  call void @llvm.dbg.declare(metadata i8* %stack_value, metadata !20, metadata !DIExpression()), !dbg !18
  call void @llvm.dbg.declare(metadata i8* %stack_value, metadata !20, metadata !DIExpression()), !dbg !18
  %0 = icmp eq i32 %num_args, 4, !dbg !18
  br i1 %0, label %assert_end, label %assert_fail, !dbg !18, !prof !21

common.ret:                                       ; preds = %assert_end12, %assert_fail11, %assert_fail9, %assert_fail7, %assert_fail5, %assert_fail3, %assert_fail1, %assert_fail
  %common.ret.op = phi i32 [ -1, %assert_fail ], [ -1, %assert_fail1 ], [ -1, %assert_fail3 ], [ -1, %assert_fail5 ], [ -1, %assert_fail7 ], [ -1, %assert_fail9 ], [ -1, %assert_fail11 ], [ %16, %assert_end12 ]
  ret i32 %common.ret.op, !dbg !18

assert_fail:                                      ; preds = %entry
  %1 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !18, !tbaa !22
  tail call void %1(i8* getelementptr inbounds ([64 x i8], [64 x i8]* @.str, i64 0, i64 0)), !dbg !18
  br label %common.ret

assert_end:                                       ; preds = %entry
  %.not = icmp eq i8* %args, null, !dbg !18
  br i1 %.not, label %assert_fail1, label %assert_end2, !dbg !18, !prof !25

assert_fail1:                                     ; preds = %assert_end
  %2 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !18, !tbaa !22
  tail call void %2(i8* getelementptr inbounds ([82 x i8], [82 x i8]* @.str.1, i64 0, i64 0)), !dbg !18
  br label %common.ret

assert_end2:                                      ; preds = %assert_end
  %.not15 = icmp eq i32* %arg_type_ids, null, !dbg !18
  br i1 %.not15, label %assert_fail3, label %assert_end4, !dbg !18, !prof !25

assert_fail3:                                     ; preds = %assert_end2
  %3 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !18, !tbaa !22
  tail call void %3(i8* getelementptr inbounds ([84 x i8], [84 x i8]* @.str.2, i64 0, i64 0)), !dbg !18
  br label %common.ret

assert_end4:                                      ; preds = %assert_end2
  %ctx_ptr.code = load i32, i32* %arg_type_ids, align 4, !dbg !18, !tbaa !26
  call void @llvm.dbg.declare(metadata i32 %ctx_ptr.code, metadata !37, metadata !DIExpression()), !dbg !18
  call void @llvm.dbg.declare(metadata i32 %ctx_ptr.code, metadata !37, metadata !DIExpression()), !dbg !18
  switch i32 %ctx_ptr.code, label %assert_fail5 [
    i32 13, label %assert_end6
    i32 7, label %assert_end6
    i32 4, label %assert_end6
    i32 3, label %assert_end6
  ], !dbg !18

assert_fail5:                                     ; preds = %assert_end4
  %4 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !18, !tbaa !22
  tail call void %4(i8* getelementptr inbounds ([139 x i8], [139 x i8]* @.str.3, i64 0, i64 0)), !dbg !18
  br label %common.ret

assert_end6:                                      ; preds = %assert_end4, %assert_end4, %assert_end4, %assert_end4
  %5 = getelementptr inbounds i32, i32* %arg_type_ids, i64 1, !dbg !18
  %r.code = load i32, i32* %5, align 4, !dbg !18, !tbaa !38
  call void @llvm.dbg.declare(metadata i32 %r.code, metadata !40, metadata !DIExpression()), !dbg !18
  call void @llvm.dbg.declare(metadata i32 %r.code, metadata !40, metadata !DIExpression()), !dbg !18
  switch i32 %r.code, label %assert_fail7 [
    i32 13, label %assert_end8
    i32 7, label %assert_end8
    i32 4, label %assert_end8
    i32 3, label %assert_end8
  ], !dbg !18

assert_fail7:                                     ; preds = %assert_end6
  %6 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !18, !tbaa !22
  tail call void %6(i8* getelementptr inbounds ([115 x i8], [115 x i8]* @.str.4, i64 0, i64 0)), !dbg !18
  br label %common.ret

assert_end8:                                      ; preds = %assert_end6, %assert_end6, %assert_end6, %assert_end6
  %7 = getelementptr inbounds i32, i32* %arg_type_ids, i64 2, !dbg !18
  %c.code = load i32, i32* %7, align 4, !dbg !18, !tbaa !41
  call void @llvm.dbg.declare(metadata i32 %c.code, metadata !44, metadata !DIExpression()), !dbg !18
  call void @llvm.dbg.declare(metadata i32 %c.code, metadata !44, metadata !DIExpression()), !dbg !18
  switch i32 %c.code, label %assert_fail9 [
    i32 13, label %assert_end10
    i32 7, label %assert_end10
    i32 4, label %assert_end10
    i32 3, label %assert_end10
  ], !dbg !18

assert_fail9:                                     ; preds = %assert_end8
  %8 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !18, !tbaa !22
  tail call void %8(i8* getelementptr inbounds ([115 x i8], [115 x i8]* @.str.5, i64 0, i64 0)), !dbg !18
  br label %common.ret

assert_end10:                                     ; preds = %assert_end8, %assert_end8, %assert_end8, %assert_end8
  %9 = getelementptr inbounds i32, i32* %arg_type_ids, i64 3, !dbg !18
  %f.code = load i32, i32* %9, align 4, !dbg !18, !tbaa !45
  call void @llvm.dbg.declare(metadata i32 %f.code, metadata !47, metadata !DIExpression()), !dbg !18
  call void @llvm.dbg.declare(metadata i32 %f.code, metadata !47, metadata !DIExpression()), !dbg !18
  switch i32 %f.code, label %assert_fail11 [
    i32 13, label %assert_end12
    i32 7, label %assert_end12
    i32 4, label %assert_end12
    i32 3, label %assert_end12
  ], !dbg !18

assert_fail11:                                    ; preds = %assert_end10
  %10 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !18, !tbaa !22
  tail call void %10(i8* getelementptr inbounds ([115 x i8], [115 x i8]* @.str.6, i64 0, i64 0)), !dbg !18
  br label %common.ret

assert_end12:                                     ; preds = %assert_end10, %assert_end10, %assert_end10, %assert_end10
  %11 = bitcast i8* %args to i8**, !dbg !18
  %ctx_ptr = load i8*, i8** %11, align 8, !dbg !18
  call void @llvm.dbg.declare(metadata i8* %ctx_ptr, metadata !48, metadata !DIExpression()), !dbg !18
  call void @llvm.dbg.declare(metadata i8* %ctx_ptr, metadata !48, metadata !DIExpression()), !dbg !18
  %12 = getelementptr inbounds i8, i8* %args, i64 8, !dbg !18
  %13 = bitcast i8* %12 to i8**, !dbg !18
  %r = load i8*, i8** %13, align 8, !dbg !18
  call void @llvm.dbg.declare(metadata i8* %r, metadata !49, metadata !DIExpression()), !dbg !18
  call void @llvm.dbg.declare(metadata i8* %r, metadata !49, metadata !DIExpression()), !dbg !18
  %14 = getelementptr inbounds i8, i8* %args, i64 16, !dbg !18
  %15 = bitcast i8* %14 to i8**, !dbg !18
  %c = load i8*, i8** %15, align 8, !dbg !18
  call void @llvm.dbg.declare(metadata i8* %c, metadata !50, metadata !DIExpression()), !dbg !18
  call void @llvm.dbg.declare(metadata i8* %c, metadata !50, metadata !DIExpression()), !dbg !18
  call void @llvm.dbg.declare(metadata i8* undef, metadata !51, metadata !DIExpression()), !dbg !18
  call void @llvm.dbg.declare(metadata i8* undef, metadata !51, metadata !DIExpression()), !dbg !18
  %16 = call fastcc i32 @__vmtir__main_compute_(i8* %r, i8* nonnull %stack_value, i32* nonnull %stack_tcode14.sub, i8* %c, i8* %ctx_ptr), !dbg !18
  br label %common.ret
}

define dllexport i32 @add(i8* noalias readonly %args, i32* noalias readonly %arg_type_ids, i32 %num_args, i8* noalias nocapture readnone %out_ret_value, i32* noalias nocapture readnone %out_ret_tcode, i8* noalias nocapture readnone %resource_handle) local_unnamed_addr #0 !dbg !52 {
entry:
  call void @llvm.dbg.value(metadata i8* %args, metadata !54, metadata !DIExpression()), !dbg !60
  call void @llvm.dbg.value(metadata i32* %arg_type_ids, metadata !55, metadata !DIExpression()), !dbg !60
  call void @llvm.dbg.value(metadata i32 %num_args, metadata !56, metadata !DIExpression()), !dbg !60
  call void @llvm.dbg.value(metadata i8* undef, metadata !57, metadata !DIExpression()), !dbg !60
  call void @llvm.dbg.value(metadata i32* undef, metadata !58, metadata !DIExpression()), !dbg !60
  call void @llvm.dbg.value(metadata i8* undef, metadata !59, metadata !DIExpression()), !dbg !60
  %0 = icmp eq i32 %num_args, 3, !dbg !60
  br i1 %0, label %assert_end, label %assert_fail, !dbg !60, !prof !21

common.ret:                                       ; preds = %assert_end70, %assert_fail69, %assert_fail67, %assert_fail65, %assert_fail63, %assert_fail61, %assert_fail57, %assert_fail55, %assert_fail53, %assert_fail51, %assert_fail49, %assert_fail47, %assert_fail45, %assert_fail43, %assert_fail39, %assert_fail37, %assert_fail35, %assert_fail33, %assert_fail31, %assert_fail29, %assert_fail27, %assert_fail25, %assert_fail23, %assert_fail21, %assert_fail19, %assert_fail17, %assert_fail15, %assert_fail13, %assert_fail11, %assert_fail9, %assert_fail7, %assert_fail5, %assert_fail3, %assert_fail1, %assert_fail
  %common.ret.op = phi i32 [ -1, %assert_fail ], [ -1, %assert_fail1 ], [ -1, %assert_fail3 ], [ -1, %assert_fail5 ], [ -1, %assert_fail7 ], [ -1, %assert_fail9 ], [ -1, %assert_fail11 ], [ -1, %assert_fail13 ], [ -1, %assert_fail15 ], [ -1, %assert_fail17 ], [ -1, %assert_fail19 ], [ -1, %assert_fail21 ], [ -1, %assert_fail23 ], [ -1, %assert_fail25 ], [ -1, %assert_fail27 ], [ -1, %assert_fail29 ], [ -1, %assert_fail31 ], [ -1, %assert_fail33 ], [ -1, %assert_fail35 ], [ -1, %assert_fail37 ], [ -1, %assert_fail39 ], [ -1, %assert_fail43 ], [ -1, %assert_fail45 ], [ -1, %assert_fail47 ], [ -1, %assert_fail49 ], [ -1, %assert_fail51 ], [ -1, %assert_fail53 ], [ -1, %assert_fail55 ], [ -1, %assert_fail57 ], [ -1, %assert_fail61 ], [ -1, %assert_fail63 ], [ -1, %assert_fail65 ], [ -1, %assert_fail67 ], [ -1, %assert_fail69 ], [ 0, %assert_end70 ]
  ret i32 %common.ret.op, !dbg !60

assert_fail:                                      ; preds = %entry
  %1 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !60, !tbaa !22
  tail call void %1(i8* getelementptr inbounds ([54 x i8], [54 x i8]* @.str.14, i64 0, i64 0)), !dbg !60
  br label %common.ret

assert_end:                                       ; preds = %entry
  %.not = icmp eq i8* %args, null, !dbg !60
  br i1 %.not, label %assert_fail1, label %assert_end2, !dbg !60, !prof !25

assert_fail1:                                     ; preds = %assert_end
  %2 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !60, !tbaa !22
  tail call void %2(i8* getelementptr inbounds ([72 x i8], [72 x i8]* @.str.15, i64 0, i64 0)), !dbg !60
  br label %common.ret

assert_end2:                                      ; preds = %assert_end
  %.not71 = icmp eq i32* %arg_type_ids, null, !dbg !60
  br i1 %.not71, label %assert_fail3, label %assert_end4, !dbg !60, !prof !25

assert_fail3:                                     ; preds = %assert_end2
  %3 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !60, !tbaa !22
  tail call void %3(i8* getelementptr inbounds ([74 x i8], [74 x i8]* @.str.16, i64 0, i64 0)), !dbg !60
  br label %common.ret

assert_end4:                                      ; preds = %assert_end2
  %var_c.code = load i32, i32* %arg_type_ids, align 4, !dbg !60, !tbaa !61
  call void @llvm.dbg.declare(metadata i32 %var_c.code, metadata !72, metadata !DIExpression()), !dbg !60
  call void @llvm.dbg.declare(metadata i32 %var_c.code, metadata !72, metadata !DIExpression()), !dbg !60
  switch i32 %var_c.code, label %assert_fail5 [
    i32 13, label %assert_end6
    i32 7, label %assert_end6
    i32 4, label %assert_end6
    i32 3, label %assert_end6
  ], !dbg !60

assert_fail5:                                     ; preds = %assert_end4
  %4 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !60, !tbaa !22
  tail call void %4(i8* getelementptr inbounds ([121 x i8], [121 x i8]* @.str.17, i64 0, i64 0)), !dbg !60
  br label %common.ret

assert_end6:                                      ; preds = %assert_end4, %assert_end4, %assert_end4, %assert_end4
  %5 = getelementptr inbounds i32, i32* %arg_type_ids, i64 1, !dbg !60
  %var_b.code = load i32, i32* %5, align 4, !dbg !60, !tbaa !73
  call void @llvm.dbg.declare(metadata i32 %var_b.code, metadata !75, metadata !DIExpression()), !dbg !60
  call void @llvm.dbg.declare(metadata i32 %var_b.code, metadata !75, metadata !DIExpression()), !dbg !60
  switch i32 %var_b.code, label %assert_fail7 [
    i32 13, label %assert_end8
    i32 7, label %assert_end8
    i32 4, label %assert_end8
    i32 3, label %assert_end8
  ], !dbg !60

assert_fail7:                                     ; preds = %assert_end6
  %6 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !60, !tbaa !22
  tail call void %6(i8* getelementptr inbounds ([121 x i8], [121 x i8]* @.str.18, i64 0, i64 0)), !dbg !60
  br label %common.ret

assert_end8:                                      ; preds = %assert_end6, %assert_end6, %assert_end6, %assert_end6
  %7 = getelementptr inbounds i32, i32* %arg_type_ids, i64 2, !dbg !60
  %var_T_add.code = load i32, i32* %7, align 4, !dbg !60, !tbaa !76
  call void @llvm.dbg.declare(metadata i32 %var_T_add.code, metadata !79, metadata !DIExpression()), !dbg !60
  call void @llvm.dbg.declare(metadata i32 %var_T_add.code, metadata !79, metadata !DIExpression()), !dbg !60
  switch i32 %var_T_add.code, label %assert_fail9 [
    i32 13, label %assert_end10
    i32 7, label %assert_end10
    i32 4, label %assert_end10
    i32 3, label %assert_end10
  ], !dbg !60

assert_fail9:                                     ; preds = %assert_end8
  %8 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !60, !tbaa !22
  tail call void %8(i8* getelementptr inbounds ([137 x i8], [137 x i8]* @.str.19, i64 0, i64 0)), !dbg !60
  br label %common.ret

assert_end10:                                     ; preds = %assert_end8, %assert_end8, %assert_end8, %assert_end8
  %9 = bitcast i8* %args to i8**, !dbg !60
  %var_c = load i8*, i8** %9, align 8, !dbg !60
  call void @llvm.dbg.declare(metadata i8* %var_c, metadata !80, metadata !DIExpression()), !dbg !60
  call void @llvm.dbg.declare(metadata i8* %var_c, metadata !80, metadata !DIExpression()), !dbg !60
  %10 = getelementptr inbounds i8, i8* %args, i64 8, !dbg !60
  %11 = bitcast i8* %10 to i8**, !dbg !60
  %var_b = load i8*, i8** %11, align 8, !dbg !60
  call void @llvm.dbg.declare(metadata i8* %var_b, metadata !81, metadata !DIExpression()), !dbg !60
  call void @llvm.dbg.declare(metadata i8* %var_b, metadata !81, metadata !DIExpression()), !dbg !60
  %12 = getelementptr inbounds i8, i8* %args, i64 16, !dbg !60
  %13 = bitcast i8* %12 to i8**, !dbg !60
  %var_T_add = load i8*, i8** %13, align 8, !dbg !60
  call void @llvm.dbg.declare(metadata i8* %var_T_add, metadata !82, metadata !DIExpression()), !dbg !60
  call void @llvm.dbg.declare(metadata i8* %var_T_add, metadata !82, metadata !DIExpression()), !dbg !60
  %.not72 = icmp eq i8* %var_c, null, !dbg !60
  br i1 %.not72, label %assert_fail11, label %assert_end12, !dbg !60, !prof !25

assert_fail11:                                    ; preds = %assert_end10
  %14 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !60, !tbaa !22
  tail call void %14(i8* getelementptr inbounds ([94 x i8], [94 x i8]* @.str.20, i64 0, i64 0)), !dbg !60
  br label %common.ret

assert_end12:                                     ; preds = %assert_end10
  %15 = getelementptr inbounds i8, i8* %var_c, i64 16, !dbg !60
  %16 = bitcast i8* %15 to i32*, !dbg !60
  %17 = load i32, i32* %16, align 4, !dbg !60
  %18 = icmp eq i32 %17, 2, !dbg !60
  br i1 %18, label %assert_end14, label %assert_fail13, !dbg !60, !prof !21

assert_fail13:                                    ; preds = %assert_end12
  %19 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !60, !tbaa !22
  tail call void %19(i8* getelementptr inbounds ([96 x i8], [96 x i8]* @.str.21, i64 0, i64 0)), !dbg !60
  br label %common.ret

assert_end14:                                     ; preds = %assert_end12
  %20 = getelementptr inbounds i8, i8* %var_c, i64 24, !dbg !60
  %21 = bitcast i8* %20 to i64**, !dbg !60
  %add.var_c.shape = load i64*, i64** %21, align 8, !dbg !60
  call void @llvm.dbg.declare(metadata i64* %add.var_c.shape, metadata !83, metadata !DIExpression()), !dbg !60
  call void @llvm.dbg.declare(metadata i64* %add.var_c.shape, metadata !83, metadata !DIExpression()), !dbg !60
  %22 = getelementptr inbounds i8, i8* %var_c, i64 32, !dbg !60
  %23 = bitcast i8* %22 to i64**, !dbg !60
  %add.var_c.strides = load i64*, i64** %23, align 8, !dbg !60
  call void @llvm.dbg.declare(metadata i64* %add.var_c.strides, metadata !86, metadata !DIExpression()), !dbg !60
  call void @llvm.dbg.declare(metadata i64* %add.var_c.strides, metadata !86, metadata !DIExpression()), !dbg !60
  %24 = getelementptr inbounds i8, i8* %var_c, i64 12, !dbg !60
  %25 = bitcast i8* %24 to i32*, !dbg !60
  %dev_id = load i32, i32* %25, align 4, !dbg !60
  call void @llvm.dbg.declare(metadata i32 %dev_id, metadata !87, metadata !DIExpression()), !dbg !60
  call void @llvm.dbg.declare(metadata i32 %dev_id, metadata !87, metadata !DIExpression()), !dbg !60
  %26 = bitcast i8* %var_c to float**, !dbg !60
  %c_void_ptr73 = load float*, float** %26, align 8, !dbg !60
  call void @llvm.dbg.declare(metadata float* %c_void_ptr73, metadata !88, metadata !DIExpression()), !dbg !60
  call void @llvm.dbg.declare(metadata float* %c_void_ptr73, metadata !88, metadata !DIExpression()), !dbg !60
  call void @llvm.assume(i1 true) [ "align"(float* %c_void_ptr73, i64 64) ], !dbg !60
  %.not74 = icmp eq i8* %var_b, null, !dbg !60
  br i1 %.not74, label %assert_fail15, label %assert_end16, !dbg !60, !prof !25

assert_fail15:                                    ; preds = %assert_end14
  %27 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !60, !tbaa !22
  tail call void %27(i8* getelementptr inbounds ([94 x i8], [94 x i8]* @.str.22, i64 0, i64 0)), !dbg !60
  br label %common.ret

assert_end16:                                     ; preds = %assert_end14
  %28 = getelementptr inbounds i8, i8* %var_b, i64 16, !dbg !60
  %29 = bitcast i8* %28 to i32*, !dbg !60
  %30 = load i32, i32* %29, align 4, !dbg !60
  %31 = icmp eq i32 %30, 1, !dbg !60
  br i1 %31, label %assert_end18, label %assert_fail17, !dbg !60, !prof !21

assert_fail17:                                    ; preds = %assert_end16
  %32 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !60, !tbaa !22
  tail call void %32(i8* getelementptr inbounds ([96 x i8], [96 x i8]* @.str.23, i64 0, i64 0)), !dbg !60
  br label %common.ret

assert_end18:                                     ; preds = %assert_end16
  %33 = getelementptr inbounds i8, i8* %var_b, i64 24, !dbg !60
  %34 = bitcast i8* %33 to i64**, !dbg !60
  %add.var_b.shape = load i64*, i64** %34, align 8, !dbg !60
  call void @llvm.dbg.declare(metadata i64* %add.var_b.shape, metadata !91, metadata !DIExpression()), !dbg !60
  call void @llvm.dbg.declare(metadata i64* %add.var_b.shape, metadata !91, metadata !DIExpression()), !dbg !60
  %35 = getelementptr inbounds i8, i8* %var_b, i64 32, !dbg !60
  %36 = bitcast i8* %35 to i64**, !dbg !60
  %add.var_b.strides = load i64*, i64** %36, align 8, !dbg !60
  call void @llvm.dbg.declare(metadata i64* %add.var_b.strides, metadata !92, metadata !DIExpression()), !dbg !60
  call void @llvm.dbg.declare(metadata i64* %add.var_b.strides, metadata !92, metadata !DIExpression()), !dbg !60
  %37 = bitcast i8* %var_b to float**, !dbg !60
  %b_void_ptr75 = load float*, float** %37, align 8, !dbg !60
  call void @llvm.dbg.declare(metadata float* %b_void_ptr75, metadata !93, metadata !DIExpression()), !dbg !60
  call void @llvm.dbg.declare(metadata float* %b_void_ptr75, metadata !93, metadata !DIExpression()), !dbg !60
  call void @llvm.assume(i1 true) [ "align"(float* %b_void_ptr75, i64 64) ], !dbg !60
  %.not76 = icmp eq i8* %var_T_add, null, !dbg !60
  br i1 %.not76, label %assert_fail19, label %assert_end20, !dbg !60, !prof !25

assert_fail19:                                    ; preds = %assert_end18
  %38 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !60, !tbaa !22
  tail call void %38(i8* getelementptr inbounds ([102 x i8], [102 x i8]* @.str.24, i64 0, i64 0)), !dbg !60
  br label %common.ret

assert_end20:                                     ; preds = %assert_end18
  %39 = getelementptr inbounds i8, i8* %var_T_add, i64 16, !dbg !60
  %40 = bitcast i8* %39 to i32*, !dbg !60
  %41 = load i32, i32* %40, align 4, !dbg !60
  %42 = icmp eq i32 %41, 2, !dbg !60
  br i1 %42, label %assert_end22, label %assert_fail21, !dbg !60, !prof !21

assert_fail21:                                    ; preds = %assert_end20
  %43 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !60, !tbaa !22
  tail call void %43(i8* getelementptr inbounds ([104 x i8], [104 x i8]* @.str.25, i64 0, i64 0)), !dbg !60
  br label %common.ret

assert_end22:                                     ; preds = %assert_end20
  %44 = getelementptr inbounds i8, i8* %var_T_add, i64 24, !dbg !60
  %45 = bitcast i8* %44 to i64**, !dbg !60
  %add.var_T_add.shape = load i64*, i64** %45, align 8, !dbg !60
  call void @llvm.dbg.declare(metadata i64* %add.var_T_add.shape, metadata !94, metadata !DIExpression()), !dbg !60
  call void @llvm.dbg.declare(metadata i64* %add.var_T_add.shape, metadata !94, metadata !DIExpression()), !dbg !60
  %46 = getelementptr inbounds i8, i8* %var_T_add, i64 32, !dbg !60
  %47 = bitcast i8* %46 to i64**, !dbg !60
  %add.var_T_add.strides = load i64*, i64** %47, align 8, !dbg !60
  call void @llvm.dbg.declare(metadata i64* %add.var_T_add.strides, metadata !95, metadata !DIExpression()), !dbg !60
  call void @llvm.dbg.declare(metadata i64* %add.var_T_add.strides, metadata !95, metadata !DIExpression()), !dbg !60
  %48 = bitcast i8* %var_T_add to float**, !dbg !60
  %T_add_void_ptr77 = load float*, float** %48, align 8, !dbg !60
  call void @llvm.dbg.declare(metadata float* %T_add_void_ptr77, metadata !96, metadata !DIExpression()), !dbg !60
  call void @llvm.dbg.declare(metadata float* %T_add_void_ptr77, metadata !96, metadata !DIExpression()), !dbg !60
  call void @llvm.assume(i1 true) [ "align"(float* %T_add_void_ptr77, i64 64) ], !dbg !60
  %49 = getelementptr inbounds i8, i8* %var_c, i64 22, !dbg !60
  %50 = bitcast i8* %49 to i16*, !dbg !60
  %51 = load i16, i16* %50, align 2, !dbg !60
  %52 = icmp eq i16 %51, 1, !dbg !60
  %53 = getelementptr inbounds i8, i8* %var_c, i64 21, !dbg !60
  %54 = load i8, i8* %53, align 1, !dbg !60
  %55 = icmp eq i8 %54, 32, !dbg !60
  %56 = getelementptr inbounds i8, i8* %var_c, i64 20, !dbg !60
  %57 = load i8, i8* %56, align 1, !dbg !60
  %58 = icmp eq i8 %57, 2, !dbg !60
  %59 = and i1 %55, %58, !dbg !60
  %60 = and i1 %52, %59, !dbg !60
  br i1 %60, label %assert_end24, label %assert_fail23, !dbg !60, !prof !21

assert_fail23:                                    ; preds = %assert_end22
  %61 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !60, !tbaa !22
  tail call void %61(i8* getelementptr inbounds ([226 x i8], [226 x i8]* @.str.26, i64 0, i64 0)), !dbg !60
  br label %common.ret

assert_end24:                                     ; preds = %assert_end22
  %62 = load i64, i64* %add.var_c.shape, align 8, !dbg !60, !tbaa !97
  %63 = icmp eq i64 %62, 2, !dbg !60
  br i1 %63, label %assert_end26, label %assert_fail25, !dbg !60, !prof !21

assert_fail25:                                    ; preds = %assert_end24
  %64 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !60, !tbaa !22
  tail call void %64(i8* getelementptr inbounds ([139 x i8], [139 x i8]* @.str.27, i64 0, i64 0)), !dbg !60
  br label %common.ret

assert_end26:                                     ; preds = %assert_end24
  %65 = getelementptr inbounds i64, i64* %add.var_c.shape, i64 1, !dbg !60
  %66 = load i64, i64* %65, align 8, !dbg !60, !tbaa !107
  %67 = icmp eq i64 %66, 2, !dbg !60
  br i1 %67, label %assert_end28, label %assert_fail27, !dbg !60, !prof !21

assert_fail27:                                    ; preds = %assert_end26
  %68 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !60, !tbaa !22
  tail call void %68(i8* getelementptr inbounds ([139 x i8], [139 x i8]* @.str.28, i64 0, i64 0)), !dbg !60
  br label %common.ret

assert_end28:                                     ; preds = %assert_end26
  %.not78 = icmp eq i64* %add.var_c.strides, null, !dbg !60
  br i1 %.not78, label %if_end, label %if_then, !dbg !60, !prof !25

if_then:                                          ; preds = %assert_end28
  %69 = load i64, i64* %add.var_c.strides, align 8, !dbg !60, !tbaa !109
  %70 = icmp eq i64 %69, 2, !dbg !60
  %71 = getelementptr inbounds i64, i64* %add.var_c.strides, i64 1, !dbg !60
  %72 = load i64, i64* %71, align 8, !dbg !60, !tbaa !119
  %73 = icmp eq i64 %72, 1, !dbg !60
  %74 = and i1 %70, %73, !dbg !60
  br i1 %74, label %if_end, label %assert_fail29, !dbg !60, !prof !21

if_end:                                           ; preds = %if_then, %assert_end28
  %75 = getelementptr inbounds i8, i8* %var_c, i64 40, !dbg !60
  %76 = bitcast i8* %75 to i64*, !dbg !60
  %77 = load i64, i64* %76, align 8, !dbg !60
  %78 = icmp eq i64 %77, 0, !dbg !60
  br i1 %78, label %assert_end32, label %assert_fail31, !dbg !60, !prof !21

assert_fail29:                                    ; preds = %if_then
  %79 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !60, !tbaa !22
  tail call void %79(i8* getelementptr inbounds ([136 x i8], [136 x i8]* @.str.29, i64 0, i64 0)), !dbg !60
  br label %common.ret

assert_fail31:                                    ; preds = %if_end
  %80 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !60, !tbaa !22
  tail call void %80(i8* getelementptr inbounds ([186 x i8], [186 x i8]* @.str.30, i64 0, i64 0)), !dbg !60
  br label %common.ret

assert_end32:                                     ; preds = %if_end
  %81 = getelementptr inbounds i8, i8* %var_c, i64 8, !dbg !60
  %82 = bitcast i8* %81 to i32*, !dbg !60
  %83 = load i32, i32* %82, align 4, !dbg !60
  %84 = icmp eq i32 %83, 1, !dbg !60
  br i1 %84, label %assert_end34, label %assert_fail33, !dbg !60, !prof !21

assert_fail33:                                    ; preds = %assert_end32
  %85 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !60, !tbaa !22
  tail call void %85(i8* getelementptr inbounds ([166 x i8], [166 x i8]* @.str.31, i64 0, i64 0)), !dbg !60
  br label %common.ret

assert_end34:                                     ; preds = %assert_end32
  %.not79 = icmp eq float* %c_void_ptr73, null, !dbg !60
  br i1 %.not79, label %assert_fail35, label %assert_end36, !dbg !60, !prof !25

assert_fail35:                                    ; preds = %assert_end34
  %86 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !60, !tbaa !22
  tail call void %86(i8* getelementptr inbounds ([85 x i8], [85 x i8]* @.str.32, i64 0, i64 0)), !dbg !60
  br label %common.ret

assert_end36:                                     ; preds = %assert_end34
  %87 = getelementptr inbounds i8, i8* %var_b, i64 22, !dbg !60
  %88 = bitcast i8* %87 to i16*, !dbg !60
  %89 = load i16, i16* %88, align 2, !dbg !60
  %90 = icmp eq i16 %89, 1, !dbg !60
  %91 = getelementptr inbounds i8, i8* %var_b, i64 21, !dbg !60
  %92 = load i8, i8* %91, align 1, !dbg !60
  %93 = icmp eq i8 %92, 32, !dbg !60
  %94 = getelementptr inbounds i8, i8* %var_b, i64 20, !dbg !60
  %95 = load i8, i8* %94, align 1, !dbg !60
  %96 = icmp eq i8 %95, 2, !dbg !60
  %97 = and i1 %93, %96, !dbg !60
  %98 = and i1 %90, %97, !dbg !60
  br i1 %98, label %assert_end38, label %assert_fail37, !dbg !60, !prof !21

assert_fail37:                                    ; preds = %assert_end36
  %99 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !60, !tbaa !22
  tail call void %99(i8* getelementptr inbounds ([226 x i8], [226 x i8]* @.str.33, i64 0, i64 0)), !dbg !60
  br label %common.ret

assert_end38:                                     ; preds = %assert_end36
  %100 = load i64, i64* %add.var_b.shape, align 8, !dbg !60, !tbaa !121
  %101 = icmp eq i64 %100, 2, !dbg !60
  br i1 %101, label %assert_end40, label %assert_fail39, !dbg !60, !prof !21

assert_fail39:                                    ; preds = %assert_end38
  %102 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !60, !tbaa !22
  tail call void %102(i8* getelementptr inbounds ([139 x i8], [139 x i8]* @.str.34, i64 0, i64 0)), !dbg !60
  br label %common.ret

assert_end40:                                     ; preds = %assert_end38
  %.not80 = icmp eq i64* %add.var_b.strides, null, !dbg !60
  br i1 %.not80, label %if_end42, label %if_then41, !dbg !60, !prof !25

if_then41:                                        ; preds = %assert_end40
  %103 = load i64, i64* %add.var_b.strides, align 8, !dbg !60, !tbaa !131
  %104 = icmp eq i64 %103, 1, !dbg !60
  br i1 %104, label %if_end42, label %assert_fail43, !dbg !60, !prof !21

if_end42:                                         ; preds = %if_then41, %assert_end40
  %105 = getelementptr inbounds i8, i8* %var_b, i64 40, !dbg !60
  %106 = bitcast i8* %105 to i64*, !dbg !60
  %107 = load i64, i64* %106, align 8, !dbg !60
  %108 = icmp eq i64 %107, 0, !dbg !60
  br i1 %108, label %assert_end46, label %assert_fail45, !dbg !60, !prof !21

assert_fail43:                                    ; preds = %if_then41
  %109 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !60, !tbaa !22
  tail call void %109(i8* getelementptr inbounds ([97 x i8], [97 x i8]* @.str.35, i64 0, i64 0)), !dbg !60
  br label %common.ret

assert_fail45:                                    ; preds = %if_end42
  %110 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !60, !tbaa !22
  tail call void %110(i8* getelementptr inbounds ([186 x i8], [186 x i8]* @.str.36, i64 0, i64 0)), !dbg !60
  br label %common.ret

assert_end46:                                     ; preds = %if_end42
  %111 = getelementptr inbounds i8, i8* %var_b, i64 8, !dbg !60
  %112 = bitcast i8* %111 to i32*, !dbg !60
  %113 = load i32, i32* %112, align 4, !dbg !60
  %114 = icmp eq i32 %113, 1, !dbg !60
  br i1 %114, label %assert_end48, label %assert_fail47, !dbg !60, !prof !21

assert_fail47:                                    ; preds = %assert_end46
  %115 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !60, !tbaa !22
  tail call void %115(i8* getelementptr inbounds ([166 x i8], [166 x i8]* @.str.37, i64 0, i64 0)), !dbg !60
  br label %common.ret

assert_end48:                                     ; preds = %assert_end46
  %116 = getelementptr inbounds i8, i8* %var_b, i64 12, !dbg !60
  %117 = bitcast i8* %116 to i32*, !dbg !60
  %118 = load i32, i32* %117, align 4, !dbg !60
  %119 = icmp eq i32 %dev_id, %118, !dbg !60
  br i1 %119, label %assert_end50, label %assert_fail49, !dbg !60, !prof !21

assert_fail49:                                    ; preds = %assert_end48
  %120 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !60, !tbaa !22
  tail call void %120(i8* getelementptr inbounds ([172 x i8], [172 x i8]* @.str.38, i64 0, i64 0)), !dbg !60
  br label %common.ret

assert_end50:                                     ; preds = %assert_end48
  %.not81 = icmp eq float* %b_void_ptr75, null, !dbg !60
  br i1 %.not81, label %assert_fail51, label %assert_end52, !dbg !60, !prof !25

assert_fail51:                                    ; preds = %assert_end50
  %121 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !60, !tbaa !22
  tail call void %121(i8* getelementptr inbounds ([85 x i8], [85 x i8]* @.str.39, i64 0, i64 0)), !dbg !60
  br label %common.ret

assert_end52:                                     ; preds = %assert_end50
  %122 = getelementptr inbounds i8, i8* %var_T_add, i64 22, !dbg !60
  %123 = bitcast i8* %122 to i16*, !dbg !60
  %124 = load i16, i16* %123, align 2, !dbg !60
  %125 = icmp eq i16 %124, 1, !dbg !60
  %126 = getelementptr inbounds i8, i8* %var_T_add, i64 21, !dbg !60
  %127 = load i8, i8* %126, align 1, !dbg !60
  %128 = icmp eq i8 %127, 32, !dbg !60
  %129 = getelementptr inbounds i8, i8* %var_T_add, i64 20, !dbg !60
  %130 = load i8, i8* %129, align 1, !dbg !60
  %131 = icmp eq i8 %130, 2, !dbg !60
  %132 = and i1 %128, %131, !dbg !60
  %133 = and i1 %125, %132, !dbg !60
  br i1 %133, label %assert_end54, label %assert_fail53, !dbg !60, !prof !21

assert_fail53:                                    ; preds = %assert_end52
  %134 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !60, !tbaa !22
  tail call void %134(i8* getelementptr inbounds ([242 x i8], [242 x i8]* @.str.40, i64 0, i64 0)), !dbg !60
  br label %common.ret

assert_end54:                                     ; preds = %assert_end52
  %135 = load i64, i64* %add.var_T_add.shape, align 8, !dbg !60, !tbaa !141
  %136 = icmp eq i64 %135, 2, !dbg !60
  br i1 %136, label %assert_end56, label %assert_fail55, !dbg !60, !prof !21

assert_fail55:                                    ; preds = %assert_end54
  %137 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !60, !tbaa !22
  tail call void %137(i8* getelementptr inbounds ([151 x i8], [151 x i8]* @.str.41, i64 0, i64 0)), !dbg !60
  br label %common.ret

assert_end56:                                     ; preds = %assert_end54
  %138 = getelementptr inbounds i64, i64* %add.var_T_add.shape, i64 1, !dbg !60
  %139 = load i64, i64* %138, align 8, !dbg !60, !tbaa !151
  %140 = icmp eq i64 %139, 2, !dbg !60
  br i1 %140, label %assert_end58, label %assert_fail57, !dbg !60, !prof !21

assert_fail57:                                    ; preds = %assert_end56
  %141 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !60, !tbaa !22
  tail call void %141(i8* getelementptr inbounds ([151 x i8], [151 x i8]* @.str.42, i64 0, i64 0)), !dbg !60
  br label %common.ret

assert_end58:                                     ; preds = %assert_end56
  %.not82 = icmp eq i64* %add.var_T_add.strides, null, !dbg !60
  br i1 %.not82, label %if_end60, label %if_then59, !dbg !60, !prof !25

if_then59:                                        ; preds = %assert_end58
  %142 = load i64, i64* %add.var_T_add.strides, align 8, !dbg !60, !tbaa !153
  %143 = icmp eq i64 %142, 2, !dbg !60
  %144 = getelementptr inbounds i64, i64* %add.var_T_add.strides, i64 1, !dbg !60
  %145 = load i64, i64* %144, align 8, !dbg !60, !tbaa !163
  %146 = icmp eq i64 %145, 1, !dbg !60
  %147 = and i1 %143, %146, !dbg !60
  br i1 %147, label %if_end60, label %assert_fail61, !dbg !60, !prof !21

if_end60:                                         ; preds = %if_then59, %assert_end58
  %148 = getelementptr inbounds i8, i8* %var_T_add, i64 40, !dbg !60
  %149 = bitcast i8* %148 to i64*, !dbg !60
  %150 = load i64, i64* %149, align 8, !dbg !60
  %151 = icmp eq i64 %150, 0, !dbg !60
  br i1 %151, label %assert_end64, label %assert_fail63, !dbg !60, !prof !21

assert_fail61:                                    ; preds = %if_then59
  %152 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !60, !tbaa !22
  tail call void %152(i8* getelementptr inbounds ([148 x i8], [148 x i8]* @.str.43, i64 0, i64 0)), !dbg !60
  br label %common.ret

assert_fail63:                                    ; preds = %if_end60
  %153 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !60, !tbaa !22
  tail call void %153(i8* getelementptr inbounds ([198 x i8], [198 x i8]* @.str.44, i64 0, i64 0)), !dbg !60
  br label %common.ret

assert_end64:                                     ; preds = %if_end60
  %154 = getelementptr inbounds i8, i8* %var_T_add, i64 8, !dbg !60
  %155 = bitcast i8* %154 to i32*, !dbg !60
  %156 = load i32, i32* %155, align 4, !dbg !60
  %157 = icmp eq i32 %156, 1, !dbg !60
  br i1 %157, label %assert_end66, label %assert_fail65, !dbg !60, !prof !21

assert_fail65:                                    ; preds = %assert_end64
  %158 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !60, !tbaa !22
  tail call void %158(i8* getelementptr inbounds ([178 x i8], [178 x i8]* @.str.45, i64 0, i64 0)), !dbg !60
  br label %common.ret

assert_end66:                                     ; preds = %assert_end64
  %159 = getelementptr inbounds i8, i8* %var_T_add, i64 12, !dbg !60
  %160 = bitcast i8* %159 to i32*, !dbg !60
  %161 = load i32, i32* %160, align 4, !dbg !60
  %162 = icmp eq i32 %dev_id, %161, !dbg !60
  br i1 %162, label %assert_end68, label %assert_fail67, !dbg !60, !prof !21

assert_fail67:                                    ; preds = %assert_end66
  %163 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !60, !tbaa !22
  tail call void %163(i8* getelementptr inbounds ([184 x i8], [184 x i8]* @.str.46, i64 0, i64 0)), !dbg !60
  br label %common.ret

assert_end68:                                     ; preds = %assert_end66
  %.not83 = icmp eq float* %T_add_void_ptr77, null, !dbg !60
  br i1 %.not83, label %assert_fail69, label %assert_end70, !dbg !60, !prof !25

assert_fail69:                                    ; preds = %assert_end68
  %164 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !60, !tbaa !22
  tail call void %164(i8* getelementptr inbounds ([93 x i8], [93 x i8]* @.str.47, i64 0, i64 0)), !dbg !60
  br label %common.ret

assert_end70:                                     ; preds = %assert_end68
  tail call fastcc void @add_compute_(float* nonnull %T_add_void_ptr77, float* nonnull %c_void_ptr73, float* nonnull %b_void_ptr75), !dbg !60
  br label %common.ret
}

define dllexport i32 @matmul(i8* noalias readonly %args, i32* noalias readonly %arg_type_ids, i32 %num_args, i8* noalias nocapture readnone %out_ret_value, i32* noalias nocapture readnone %out_ret_tcode, i8* noalias nocapture readnone %resource_handle) local_unnamed_addr #0 !dbg !165 {
entry:
  call void @llvm.dbg.value(metadata i8* %args, metadata !167, metadata !DIExpression()), !dbg !173
  call void @llvm.dbg.value(metadata i32* %arg_type_ids, metadata !168, metadata !DIExpression()), !dbg !173
  call void @llvm.dbg.value(metadata i32 %num_args, metadata !169, metadata !DIExpression()), !dbg !173
  call void @llvm.dbg.value(metadata i8* undef, metadata !170, metadata !DIExpression()), !dbg !173
  call void @llvm.dbg.value(metadata i32* undef, metadata !171, metadata !DIExpression()), !dbg !173
  call void @llvm.dbg.value(metadata i8* undef, metadata !172, metadata !DIExpression()), !dbg !173
  %0 = icmp eq i32 %num_args, 3, !dbg !173
  br i1 %0, label %assert_end, label %assert_fail, !dbg !173, !prof !21

common.ret:                                       ; preds = %assert_end72, %assert_fail71, %assert_fail69, %assert_fail67, %assert_fail65, %assert_fail63, %assert_fail59, %assert_fail57, %assert_fail55, %assert_fail53, %assert_fail51, %assert_fail49, %assert_fail47, %assert_fail45, %assert_fail41, %assert_fail39, %assert_fail37, %assert_fail35, %assert_fail33, %assert_fail31, %assert_fail29, %assert_fail27, %assert_fail25, %assert_fail23, %assert_fail21, %assert_fail19, %assert_fail17, %assert_fail15, %assert_fail13, %assert_fail11, %assert_fail9, %assert_fail7, %assert_fail5, %assert_fail3, %assert_fail1, %assert_fail
  %common.ret.op = phi i32 [ -1, %assert_fail ], [ -1, %assert_fail1 ], [ -1, %assert_fail3 ], [ -1, %assert_fail5 ], [ -1, %assert_fail7 ], [ -1, %assert_fail9 ], [ -1, %assert_fail11 ], [ -1, %assert_fail13 ], [ -1, %assert_fail15 ], [ -1, %assert_fail17 ], [ -1, %assert_fail19 ], [ -1, %assert_fail21 ], [ -1, %assert_fail23 ], [ -1, %assert_fail25 ], [ -1, %assert_fail27 ], [ -1, %assert_fail29 ], [ -1, %assert_fail31 ], [ -1, %assert_fail33 ], [ -1, %assert_fail35 ], [ -1, %assert_fail37 ], [ -1, %assert_fail39 ], [ -1, %assert_fail41 ], [ -1, %assert_fail45 ], [ -1, %assert_fail47 ], [ -1, %assert_fail49 ], [ -1, %assert_fail51 ], [ -1, %assert_fail53 ], [ -1, %assert_fail55 ], [ -1, %assert_fail57 ], [ -1, %assert_fail59 ], [ -1, %assert_fail63 ], [ -1, %assert_fail65 ], [ -1, %assert_fail67 ], [ -1, %assert_fail69 ], [ -1, %assert_fail71 ], [ 0, %assert_end72 ]
  ret i32 %common.ret.op, !dbg !173

assert_fail:                                      ; preds = %entry
  %1 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !173, !tbaa !22
  tail call void %1(i8* getelementptr inbounds ([57 x i8], [57 x i8]* @.str.48, i64 0, i64 0)), !dbg !173
  br label %common.ret

assert_end:                                       ; preds = %entry
  %.not = icmp eq i8* %args, null, !dbg !173
  br i1 %.not, label %assert_fail1, label %assert_end2, !dbg !173, !prof !25

assert_fail1:                                     ; preds = %assert_end
  %2 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !173, !tbaa !22
  tail call void %2(i8* getelementptr inbounds ([75 x i8], [75 x i8]* @.str.49, i64 0, i64 0)), !dbg !173
  br label %common.ret

assert_end2:                                      ; preds = %assert_end
  %.not73 = icmp eq i32* %arg_type_ids, null, !dbg !173
  br i1 %.not73, label %assert_fail3, label %assert_end4, !dbg !173, !prof !25

assert_fail3:                                     ; preds = %assert_end2
  %3 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !173, !tbaa !22
  tail call void %3(i8* getelementptr inbounds ([77 x i8], [77 x i8]* @.str.50, i64 0, i64 0)), !dbg !173
  br label %common.ret

assert_end4:                                      ; preds = %assert_end2
  %var_x.code = load i32, i32* %arg_type_ids, align 4, !dbg !173, !tbaa !174
  call void @llvm.dbg.declare(metadata i32 %var_x.code, metadata !185, metadata !DIExpression()), !dbg !173
  call void @llvm.dbg.declare(metadata i32 %var_x.code, metadata !185, metadata !DIExpression()), !dbg !173
  switch i32 %var_x.code, label %assert_fail5 [
    i32 13, label %assert_end6
    i32 7, label %assert_end6
    i32 4, label %assert_end6
    i32 3, label %assert_end6
  ], !dbg !173

assert_fail5:                                     ; preds = %assert_end4
  %4 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !173, !tbaa !22
  tail call void %4(i8* getelementptr inbounds ([124 x i8], [124 x i8]* @.str.51, i64 0, i64 0)), !dbg !173
  br label %common.ret

assert_end6:                                      ; preds = %assert_end4, %assert_end4, %assert_end4, %assert_end4
  %5 = getelementptr inbounds i32, i32* %arg_type_ids, i64 1, !dbg !173
  %var_w.code = load i32, i32* %5, align 4, !dbg !173, !tbaa !186
  call void @llvm.dbg.declare(metadata i32 %var_w.code, metadata !188, metadata !DIExpression()), !dbg !173
  call void @llvm.dbg.declare(metadata i32 %var_w.code, metadata !188, metadata !DIExpression()), !dbg !173
  switch i32 %var_w.code, label %assert_fail7 [
    i32 13, label %assert_end8
    i32 7, label %assert_end8
    i32 4, label %assert_end8
    i32 3, label %assert_end8
  ], !dbg !173

assert_fail7:                                     ; preds = %assert_end6
  %6 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !173, !tbaa !22
  tail call void %6(i8* getelementptr inbounds ([124 x i8], [124 x i8]* @.str.52, i64 0, i64 0)), !dbg !173
  br label %common.ret

assert_end8:                                      ; preds = %assert_end6, %assert_end6, %assert_end6, %assert_end6
  %7 = getelementptr inbounds i32, i32* %arg_type_ids, i64 2, !dbg !173
  %var_matmul.code = load i32, i32* %7, align 4, !dbg !173, !tbaa !189
  call void @llvm.dbg.declare(metadata i32 %var_matmul.code, metadata !192, metadata !DIExpression()), !dbg !173
  call void @llvm.dbg.declare(metadata i32 %var_matmul.code, metadata !192, metadata !DIExpression()), !dbg !173
  switch i32 %var_matmul.code, label %assert_fail9 [
    i32 13, label %assert_end10
    i32 7, label %assert_end10
    i32 4, label %assert_end10
    i32 3, label %assert_end10
  ], !dbg !173

assert_fail9:                                     ; preds = %assert_end8
  %8 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !173, !tbaa !22
  tail call void %8(i8* getelementptr inbounds ([144 x i8], [144 x i8]* @.str.53, i64 0, i64 0)), !dbg !173
  br label %common.ret

assert_end10:                                     ; preds = %assert_end8, %assert_end8, %assert_end8, %assert_end8
  %9 = bitcast i8* %args to i8**, !dbg !173
  %var_x = load i8*, i8** %9, align 8, !dbg !173
  call void @llvm.dbg.declare(metadata i8* %var_x, metadata !193, metadata !DIExpression()), !dbg !173
  call void @llvm.dbg.declare(metadata i8* %var_x, metadata !193, metadata !DIExpression()), !dbg !173
  %10 = getelementptr inbounds i8, i8* %args, i64 8, !dbg !173
  %11 = bitcast i8* %10 to i8**, !dbg !173
  %var_w = load i8*, i8** %11, align 8, !dbg !173
  call void @llvm.dbg.declare(metadata i8* %var_w, metadata !194, metadata !DIExpression()), !dbg !173
  call void @llvm.dbg.declare(metadata i8* %var_w, metadata !194, metadata !DIExpression()), !dbg !173
  %12 = getelementptr inbounds i8, i8* %args, i64 16, !dbg !173
  %13 = bitcast i8* %12 to i8**, !dbg !173
  %var_matmul = load i8*, i8** %13, align 8, !dbg !173
  call void @llvm.dbg.declare(metadata i8* %var_matmul, metadata !195, metadata !DIExpression()), !dbg !173
  call void @llvm.dbg.declare(metadata i8* %var_matmul, metadata !195, metadata !DIExpression()), !dbg !173
  %.not74 = icmp eq i8* %var_x, null, !dbg !173
  br i1 %.not74, label %assert_fail11, label %assert_end12, !dbg !173, !prof !25

assert_fail11:                                    ; preds = %assert_end10
  %14 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !173, !tbaa !22
  tail call void %14(i8* getelementptr inbounds ([97 x i8], [97 x i8]* @.str.54, i64 0, i64 0)), !dbg !173
  br label %common.ret

assert_end12:                                     ; preds = %assert_end10
  %15 = getelementptr inbounds i8, i8* %var_x, i64 16, !dbg !173
  %16 = bitcast i8* %15 to i32*, !dbg !173
  %17 = load i32, i32* %16, align 4, !dbg !173
  %18 = icmp eq i32 %17, 2, !dbg !173
  br i1 %18, label %assert_end14, label %assert_fail13, !dbg !173, !prof !21

assert_fail13:                                    ; preds = %assert_end12
  %19 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !173, !tbaa !22
  tail call void %19(i8* getelementptr inbounds ([99 x i8], [99 x i8]* @.str.55, i64 0, i64 0)), !dbg !173
  br label %common.ret

assert_end14:                                     ; preds = %assert_end12
  %20 = getelementptr inbounds i8, i8* %var_x, i64 24, !dbg !173
  %21 = bitcast i8* %20 to i64**, !dbg !173
  %matmul.var_x.shape = load i64*, i64** %21, align 8, !dbg !173
  call void @llvm.dbg.declare(metadata i64* %matmul.var_x.shape, metadata !196, metadata !DIExpression()), !dbg !173
  call void @llvm.dbg.declare(metadata i64* %matmul.var_x.shape, metadata !196, metadata !DIExpression()), !dbg !173
  %22 = getelementptr inbounds i8, i8* %var_x, i64 32, !dbg !173
  %23 = bitcast i8* %22 to i64**, !dbg !173
  %matmul.var_x.strides = load i64*, i64** %23, align 8, !dbg !173
  call void @llvm.dbg.declare(metadata i64* %matmul.var_x.strides, metadata !197, metadata !DIExpression()), !dbg !173
  call void @llvm.dbg.declare(metadata i64* %matmul.var_x.strides, metadata !197, metadata !DIExpression()), !dbg !173
  %24 = getelementptr inbounds i8, i8* %var_x, i64 12, !dbg !173
  %25 = bitcast i8* %24 to i32*, !dbg !173
  %dev_id = load i32, i32* %25, align 4, !dbg !173
  call void @llvm.dbg.declare(metadata i32 %dev_id, metadata !198, metadata !DIExpression()), !dbg !173
  call void @llvm.dbg.declare(metadata i32 %dev_id, metadata !198, metadata !DIExpression()), !dbg !173
  %26 = bitcast i8* %var_x to float**, !dbg !173
  %x_void_ptr75 = load float*, float** %26, align 8, !dbg !173
  call void @llvm.dbg.declare(metadata float* %x_void_ptr75, metadata !199, metadata !DIExpression()), !dbg !173
  call void @llvm.dbg.declare(metadata float* %x_void_ptr75, metadata !199, metadata !DIExpression()), !dbg !173
  call void @llvm.assume(i1 true) [ "align"(float* %x_void_ptr75, i64 64) ], !dbg !173
  %.not76 = icmp eq i8* %var_w, null, !dbg !173
  br i1 %.not76, label %assert_fail15, label %assert_end16, !dbg !173, !prof !25

assert_fail15:                                    ; preds = %assert_end14
  %27 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !173, !tbaa !22
  tail call void %27(i8* getelementptr inbounds ([97 x i8], [97 x i8]* @.str.56, i64 0, i64 0)), !dbg !173
  br label %common.ret

assert_end16:                                     ; preds = %assert_end14
  %28 = getelementptr inbounds i8, i8* %var_w, i64 16, !dbg !173
  %29 = bitcast i8* %28 to i32*, !dbg !173
  %30 = load i32, i32* %29, align 4, !dbg !173
  %31 = icmp eq i32 %30, 2, !dbg !173
  br i1 %31, label %assert_end18, label %assert_fail17, !dbg !173, !prof !21

assert_fail17:                                    ; preds = %assert_end16
  %32 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !173, !tbaa !22
  tail call void %32(i8* getelementptr inbounds ([99 x i8], [99 x i8]* @.str.57, i64 0, i64 0)), !dbg !173
  br label %common.ret

assert_end18:                                     ; preds = %assert_end16
  %33 = getelementptr inbounds i8, i8* %var_w, i64 24, !dbg !173
  %34 = bitcast i8* %33 to i64**, !dbg !173
  %matmul.var_w.shape = load i64*, i64** %34, align 8, !dbg !173
  call void @llvm.dbg.declare(metadata i64* %matmul.var_w.shape, metadata !200, metadata !DIExpression()), !dbg !173
  call void @llvm.dbg.declare(metadata i64* %matmul.var_w.shape, metadata !200, metadata !DIExpression()), !dbg !173
  %35 = getelementptr inbounds i8, i8* %var_w, i64 32, !dbg !173
  %36 = bitcast i8* %35 to i64**, !dbg !173
  %matmul.var_w.strides = load i64*, i64** %36, align 8, !dbg !173
  call void @llvm.dbg.declare(metadata i64* %matmul.var_w.strides, metadata !201, metadata !DIExpression()), !dbg !173
  call void @llvm.dbg.declare(metadata i64* %matmul.var_w.strides, metadata !201, metadata !DIExpression()), !dbg !173
  %37 = bitcast i8* %var_w to float**, !dbg !173
  %w_void_ptr77 = load float*, float** %37, align 8, !dbg !173
  call void @llvm.dbg.declare(metadata float* %w_void_ptr77, metadata !202, metadata !DIExpression()), !dbg !173
  call void @llvm.dbg.declare(metadata float* %w_void_ptr77, metadata !202, metadata !DIExpression()), !dbg !173
  call void @llvm.assume(i1 true) [ "align"(float* %w_void_ptr77, i64 64) ], !dbg !173
  %.not78 = icmp eq i8* %var_matmul, null, !dbg !173
  br i1 %.not78, label %assert_fail19, label %assert_end20, !dbg !173, !prof !25

assert_fail19:                                    ; preds = %assert_end18
  %38 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !173, !tbaa !22
  tail call void %38(i8* getelementptr inbounds ([107 x i8], [107 x i8]* @.str.58, i64 0, i64 0)), !dbg !173
  br label %common.ret

assert_end20:                                     ; preds = %assert_end18
  %39 = getelementptr inbounds i8, i8* %var_matmul, i64 16, !dbg !173
  %40 = bitcast i8* %39 to i32*, !dbg !173
  %41 = load i32, i32* %40, align 4, !dbg !173
  %42 = icmp eq i32 %41, 2, !dbg !173
  br i1 %42, label %assert_end22, label %assert_fail21, !dbg !173, !prof !21

assert_fail21:                                    ; preds = %assert_end20
  %43 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !173, !tbaa !22
  tail call void %43(i8* getelementptr inbounds ([109 x i8], [109 x i8]* @.str.59, i64 0, i64 0)), !dbg !173
  br label %common.ret

assert_end22:                                     ; preds = %assert_end20
  %44 = getelementptr inbounds i8, i8* %var_matmul, i64 24, !dbg !173
  %45 = bitcast i8* %44 to i64**, !dbg !173
  %matmul.var_matmul.shape = load i64*, i64** %45, align 8, !dbg !173
  call void @llvm.dbg.declare(metadata i64* %matmul.var_matmul.shape, metadata !203, metadata !DIExpression()), !dbg !173
  call void @llvm.dbg.declare(metadata i64* %matmul.var_matmul.shape, metadata !203, metadata !DIExpression()), !dbg !173
  %46 = getelementptr inbounds i8, i8* %var_matmul, i64 32, !dbg !173
  %47 = bitcast i8* %46 to i64**, !dbg !173
  %matmul.var_matmul.strides = load i64*, i64** %47, align 8, !dbg !173
  call void @llvm.dbg.declare(metadata i64* %matmul.var_matmul.strides, metadata !204, metadata !DIExpression()), !dbg !173
  call void @llvm.dbg.declare(metadata i64* %matmul.var_matmul.strides, metadata !204, metadata !DIExpression()), !dbg !173
  %48 = bitcast i8* %var_matmul to float**, !dbg !173
  %matmul_void_ptr79 = load float*, float** %48, align 8, !dbg !173
  call void @llvm.dbg.declare(metadata float* %matmul_void_ptr79, metadata !205, metadata !DIExpression()), !dbg !173
  call void @llvm.dbg.declare(metadata float* %matmul_void_ptr79, metadata !205, metadata !DIExpression()), !dbg !173
  call void @llvm.assume(i1 true) [ "align"(float* %matmul_void_ptr79, i64 64) ], !dbg !173
  %49 = getelementptr inbounds i8, i8* %var_x, i64 22, !dbg !173
  %50 = bitcast i8* %49 to i16*, !dbg !173
  %51 = load i16, i16* %50, align 2, !dbg !173
  %52 = icmp eq i16 %51, 1, !dbg !173
  %53 = getelementptr inbounds i8, i8* %var_x, i64 21, !dbg !173
  %54 = load i8, i8* %53, align 1, !dbg !173
  %55 = icmp eq i8 %54, 32, !dbg !173
  %56 = getelementptr inbounds i8, i8* %var_x, i64 20, !dbg !173
  %57 = load i8, i8* %56, align 1, !dbg !173
  %58 = icmp eq i8 %57, 2, !dbg !173
  %59 = and i1 %55, %58, !dbg !173
  %60 = and i1 %52, %59, !dbg !173
  br i1 %60, label %assert_end24, label %assert_fail23, !dbg !173, !prof !21

assert_fail23:                                    ; preds = %assert_end22
  %61 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !173, !tbaa !22
  tail call void %61(i8* getelementptr inbounds ([229 x i8], [229 x i8]* @.str.60, i64 0, i64 0)), !dbg !173
  br label %common.ret

assert_end24:                                     ; preds = %assert_end22
  %62 = load i64, i64* %matmul.var_x.shape, align 8, !dbg !173, !tbaa !206
  %63 = icmp eq i64 %62, 2, !dbg !173
  br i1 %63, label %assert_end26, label %assert_fail25, !dbg !173, !prof !21

assert_fail25:                                    ; preds = %assert_end24
  %64 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !173, !tbaa !22
  tail call void %64(i8* getelementptr inbounds ([148 x i8], [148 x i8]* @.str.61, i64 0, i64 0)), !dbg !173
  br label %common.ret

assert_end26:                                     ; preds = %assert_end24
  %65 = getelementptr inbounds i64, i64* %matmul.var_x.shape, i64 1, !dbg !173
  %66 = load i64, i64* %65, align 8, !dbg !173, !tbaa !216
  %67 = icmp eq i64 %66, 3, !dbg !173
  br i1 %67, label %assert_end28, label %assert_fail27, !dbg !173, !prof !21

assert_fail27:                                    ; preds = %assert_end26
  %68 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !173, !tbaa !22
  tail call void %68(i8* getelementptr inbounds ([148 x i8], [148 x i8]* @.str.62, i64 0, i64 0)), !dbg !173
  br label %common.ret

assert_end28:                                     ; preds = %assert_end26
  %.not80 = icmp eq i64* %matmul.var_x.strides, null, !dbg !173
  br i1 %.not80, label %if_end, label %if_then, !dbg !173, !prof !25

if_then:                                          ; preds = %assert_end28
  %69 = load i64, i64* %matmul.var_x.strides, align 8, !dbg !173, !tbaa !218
  %70 = icmp eq i64 %69, 3, !dbg !173
  %71 = getelementptr inbounds i64, i64* %matmul.var_x.strides, i64 1, !dbg !173
  %72 = load i64, i64* %71, align 8, !dbg !173, !tbaa !228
  %73 = icmp eq i64 %72, 1, !dbg !173
  %74 = and i1 %70, %73, !dbg !173
  br i1 %74, label %if_end, label %assert_fail29, !dbg !173, !prof !21

if_end:                                           ; preds = %if_then, %assert_end28
  %75 = getelementptr inbounds i8, i8* %var_x, i64 40, !dbg !173
  %76 = bitcast i8* %75 to i64*, !dbg !173
  %77 = load i64, i64* %76, align 8, !dbg !173
  %78 = icmp eq i64 %77, 0, !dbg !173
  br i1 %78, label %assert_end32, label %assert_fail31, !dbg !173, !prof !21

assert_fail29:                                    ; preds = %if_then
  %79 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !173, !tbaa !22
  tail call void %79(i8* getelementptr inbounds ([145 x i8], [145 x i8]* @.str.63, i64 0, i64 0)), !dbg !173
  br label %common.ret

assert_fail31:                                    ; preds = %if_end
  %80 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !173, !tbaa !22
  tail call void %80(i8* getelementptr inbounds ([189 x i8], [189 x i8]* @.str.64, i64 0, i64 0)), !dbg !173
  br label %common.ret

assert_end32:                                     ; preds = %if_end
  %81 = getelementptr inbounds i8, i8* %var_x, i64 8, !dbg !173
  %82 = bitcast i8* %81 to i32*, !dbg !173
  %83 = load i32, i32* %82, align 4, !dbg !173
  %84 = icmp eq i32 %83, 1, !dbg !173
  br i1 %84, label %assert_end34, label %assert_fail33, !dbg !173, !prof !21

assert_fail33:                                    ; preds = %assert_end32
  %85 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !173, !tbaa !22
  tail call void %85(i8* getelementptr inbounds ([169 x i8], [169 x i8]* @.str.65, i64 0, i64 0)), !dbg !173
  br label %common.ret

assert_end34:                                     ; preds = %assert_end32
  %.not81 = icmp eq float* %x_void_ptr75, null, !dbg !173
  br i1 %.not81, label %assert_fail35, label %assert_end36, !dbg !173, !prof !25

assert_fail35:                                    ; preds = %assert_end34
  %86 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !173, !tbaa !22
  tail call void %86(i8* getelementptr inbounds ([88 x i8], [88 x i8]* @.str.66, i64 0, i64 0)), !dbg !173
  br label %common.ret

assert_end36:                                     ; preds = %assert_end34
  %87 = getelementptr inbounds i8, i8* %var_w, i64 22, !dbg !173
  %88 = bitcast i8* %87 to i16*, !dbg !173
  %89 = load i16, i16* %88, align 2, !dbg !173
  %90 = icmp eq i16 %89, 1, !dbg !173
  %91 = getelementptr inbounds i8, i8* %var_w, i64 21, !dbg !173
  %92 = load i8, i8* %91, align 1, !dbg !173
  %93 = icmp eq i8 %92, 32, !dbg !173
  %94 = getelementptr inbounds i8, i8* %var_w, i64 20, !dbg !173
  %95 = load i8, i8* %94, align 1, !dbg !173
  %96 = icmp eq i8 %95, 2, !dbg !173
  %97 = and i1 %93, %96, !dbg !173
  %98 = and i1 %90, %97, !dbg !173
  br i1 %98, label %assert_end38, label %assert_fail37, !dbg !173, !prof !21

assert_fail37:                                    ; preds = %assert_end36
  %99 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !173, !tbaa !22
  tail call void %99(i8* getelementptr inbounds ([229 x i8], [229 x i8]* @.str.67, i64 0, i64 0)), !dbg !173
  br label %common.ret

assert_end38:                                     ; preds = %assert_end36
  %100 = load i64, i64* %matmul.var_w.shape, align 8, !dbg !173, !tbaa !230
  %101 = icmp eq i64 %100, 3, !dbg !173
  br i1 %101, label %assert_end40, label %assert_fail39, !dbg !173, !prof !21

assert_fail39:                                    ; preds = %assert_end38
  %102 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !173, !tbaa !22
  tail call void %102(i8* getelementptr inbounds ([148 x i8], [148 x i8]* @.str.68, i64 0, i64 0)), !dbg !173
  br label %common.ret

assert_end40:                                     ; preds = %assert_end38
  %103 = getelementptr inbounds i64, i64* %matmul.var_w.shape, i64 1, !dbg !173
  %104 = load i64, i64* %103, align 8, !dbg !173, !tbaa !240
  %105 = icmp eq i64 %104, 2, !dbg !173
  br i1 %105, label %assert_end42, label %assert_fail41, !dbg !173, !prof !21

assert_fail41:                                    ; preds = %assert_end40
  %106 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !173, !tbaa !22
  tail call void %106(i8* getelementptr inbounds ([148 x i8], [148 x i8]* @.str.69, i64 0, i64 0)), !dbg !173
  br label %common.ret

assert_end42:                                     ; preds = %assert_end40
  %.not82 = icmp eq i64* %matmul.var_w.strides, null, !dbg !173
  br i1 %.not82, label %if_end44, label %if_then43, !dbg !173, !prof !25

if_then43:                                        ; preds = %assert_end42
  %107 = load i64, i64* %matmul.var_w.strides, align 8, !dbg !173, !tbaa !242
  %108 = icmp eq i64 %107, 2, !dbg !173
  %109 = getelementptr inbounds i64, i64* %matmul.var_w.strides, i64 1, !dbg !173
  %110 = load i64, i64* %109, align 8, !dbg !173, !tbaa !252
  %111 = icmp eq i64 %110, 1, !dbg !173
  %112 = and i1 %108, %111, !dbg !173
  br i1 %112, label %if_end44, label %assert_fail45, !dbg !173, !prof !21

if_end44:                                         ; preds = %if_then43, %assert_end42
  %113 = getelementptr inbounds i8, i8* %var_w, i64 40, !dbg !173
  %114 = bitcast i8* %113 to i64*, !dbg !173
  %115 = load i64, i64* %114, align 8, !dbg !173
  %116 = icmp eq i64 %115, 0, !dbg !173
  br i1 %116, label %assert_end48, label %assert_fail47, !dbg !173, !prof !21

assert_fail45:                                    ; preds = %if_then43
  %117 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !173, !tbaa !22
  tail call void %117(i8* getelementptr inbounds ([145 x i8], [145 x i8]* @.str.70, i64 0, i64 0)), !dbg !173
  br label %common.ret

assert_fail47:                                    ; preds = %if_end44
  %118 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !173, !tbaa !22
  tail call void %118(i8* getelementptr inbounds ([189 x i8], [189 x i8]* @.str.71, i64 0, i64 0)), !dbg !173
  br label %common.ret

assert_end48:                                     ; preds = %if_end44
  %119 = getelementptr inbounds i8, i8* %var_w, i64 8, !dbg !173
  %120 = bitcast i8* %119 to i32*, !dbg !173
  %121 = load i32, i32* %120, align 4, !dbg !173
  %122 = icmp eq i32 %121, 1, !dbg !173
  br i1 %122, label %assert_end50, label %assert_fail49, !dbg !173, !prof !21

assert_fail49:                                    ; preds = %assert_end48
  %123 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !173, !tbaa !22
  tail call void %123(i8* getelementptr inbounds ([169 x i8], [169 x i8]* @.str.72, i64 0, i64 0)), !dbg !173
  br label %common.ret

assert_end50:                                     ; preds = %assert_end48
  %124 = getelementptr inbounds i8, i8* %var_w, i64 12, !dbg !173
  %125 = bitcast i8* %124 to i32*, !dbg !173
  %126 = load i32, i32* %125, align 4, !dbg !173
  %127 = icmp eq i32 %dev_id, %126, !dbg !173
  br i1 %127, label %assert_end52, label %assert_fail51, !dbg !173, !prof !21

assert_fail51:                                    ; preds = %assert_end50
  %128 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !173, !tbaa !22
  tail call void %128(i8* getelementptr inbounds ([175 x i8], [175 x i8]* @.str.73, i64 0, i64 0)), !dbg !173
  br label %common.ret

assert_end52:                                     ; preds = %assert_end50
  %.not83 = icmp eq float* %w_void_ptr77, null, !dbg !173
  br i1 %.not83, label %assert_fail53, label %assert_end54, !dbg !173, !prof !25

assert_fail53:                                    ; preds = %assert_end52
  %129 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !173, !tbaa !22
  tail call void %129(i8* getelementptr inbounds ([88 x i8], [88 x i8]* @.str.74, i64 0, i64 0)), !dbg !173
  br label %common.ret

assert_end54:                                     ; preds = %assert_end52
  %130 = getelementptr inbounds i8, i8* %var_matmul, i64 22, !dbg !173
  %131 = bitcast i8* %130 to i16*, !dbg !173
  %132 = load i16, i16* %131, align 2, !dbg !173
  %133 = icmp eq i16 %132, 1, !dbg !173
  %134 = getelementptr inbounds i8, i8* %var_matmul, i64 21, !dbg !173
  %135 = load i8, i8* %134, align 1, !dbg !173
  %136 = icmp eq i8 %135, 32, !dbg !173
  %137 = getelementptr inbounds i8, i8* %var_matmul, i64 20, !dbg !173
  %138 = load i8, i8* %137, align 1, !dbg !173
  %139 = icmp eq i8 %138, 2, !dbg !173
  %140 = and i1 %136, %139, !dbg !173
  %141 = and i1 %133, %140, !dbg !173
  br i1 %141, label %assert_end56, label %assert_fail55, !dbg !173, !prof !21

assert_fail55:                                    ; preds = %assert_end54
  %142 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !173, !tbaa !22
  tail call void %142(i8* getelementptr inbounds ([249 x i8], [249 x i8]* @.str.75, i64 0, i64 0)), !dbg !173
  br label %common.ret

assert_end56:                                     ; preds = %assert_end54
  %143 = load i64, i64* %matmul.var_matmul.shape, align 8, !dbg !173, !tbaa !254
  %144 = icmp eq i64 %143, 2, !dbg !173
  br i1 %144, label %assert_end58, label %assert_fail57, !dbg !173, !prof !21

assert_fail57:                                    ; preds = %assert_end56
  %145 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !173, !tbaa !22
  tail call void %145(i8* getelementptr inbounds ([163 x i8], [163 x i8]* @.str.76, i64 0, i64 0)), !dbg !173
  br label %common.ret

assert_end58:                                     ; preds = %assert_end56
  %146 = getelementptr inbounds i64, i64* %matmul.var_matmul.shape, i64 1, !dbg !173
  %147 = load i64, i64* %146, align 8, !dbg !173, !tbaa !264
  %148 = icmp eq i64 %147, 2, !dbg !173
  br i1 %148, label %assert_end60, label %assert_fail59, !dbg !173, !prof !21

assert_fail59:                                    ; preds = %assert_end58
  %149 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !173, !tbaa !22
  tail call void %149(i8* getelementptr inbounds ([163 x i8], [163 x i8]* @.str.77, i64 0, i64 0)), !dbg !173
  br label %common.ret

assert_end60:                                     ; preds = %assert_end58
  %.not84 = icmp eq i64* %matmul.var_matmul.strides, null, !dbg !173
  br i1 %.not84, label %if_end62, label %if_then61, !dbg !173, !prof !25

if_then61:                                        ; preds = %assert_end60
  %150 = load i64, i64* %matmul.var_matmul.strides, align 8, !dbg !173, !tbaa !266
  %151 = icmp eq i64 %150, 2, !dbg !173
  %152 = getelementptr inbounds i64, i64* %matmul.var_matmul.strides, i64 1, !dbg !173
  %153 = load i64, i64* %152, align 8, !dbg !173, !tbaa !276
  %154 = icmp eq i64 %153, 1, !dbg !173
  %155 = and i1 %151, %154, !dbg !173
  br i1 %155, label %if_end62, label %assert_fail63, !dbg !173, !prof !21

if_end62:                                         ; preds = %if_then61, %assert_end60
  %156 = getelementptr inbounds i8, i8* %var_matmul, i64 40, !dbg !173
  %157 = bitcast i8* %156 to i64*, !dbg !173
  %158 = load i64, i64* %157, align 8, !dbg !173
  %159 = icmp eq i64 %158, 0, !dbg !173
  br i1 %159, label %assert_end66, label %assert_fail65, !dbg !173, !prof !21

assert_fail63:                                    ; preds = %if_then61
  %160 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !173, !tbaa !22
  tail call void %160(i8* getelementptr inbounds ([160 x i8], [160 x i8]* @.str.78, i64 0, i64 0)), !dbg !173
  br label %common.ret

assert_fail65:                                    ; preds = %if_end62
  %161 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !173, !tbaa !22
  tail call void %161(i8* getelementptr inbounds ([204 x i8], [204 x i8]* @.str.79, i64 0, i64 0)), !dbg !173
  br label %common.ret

assert_end66:                                     ; preds = %if_end62
  %162 = getelementptr inbounds i8, i8* %var_matmul, i64 8, !dbg !173
  %163 = bitcast i8* %162 to i32*, !dbg !173
  %164 = load i32, i32* %163, align 4, !dbg !173
  %165 = icmp eq i32 %164, 1, !dbg !173
  br i1 %165, label %assert_end68, label %assert_fail67, !dbg !173, !prof !21

assert_fail67:                                    ; preds = %assert_end66
  %166 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !173, !tbaa !22
  tail call void %166(i8* getelementptr inbounds ([184 x i8], [184 x i8]* @.str.80, i64 0, i64 0)), !dbg !173
  br label %common.ret

assert_end68:                                     ; preds = %assert_end66
  %167 = getelementptr inbounds i8, i8* %var_matmul, i64 12, !dbg !173
  %168 = bitcast i8* %167 to i32*, !dbg !173
  %169 = load i32, i32* %168, align 4, !dbg !173
  %170 = icmp eq i32 %dev_id, %169, !dbg !173
  br i1 %170, label %assert_end70, label %assert_fail69, !dbg !173, !prof !21

assert_fail69:                                    ; preds = %assert_end68
  %171 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !173, !tbaa !22
  tail call void %171(i8* getelementptr inbounds ([190 x i8], [190 x i8]* @.str.81, i64 0, i64 0)), !dbg !173
  br label %common.ret

assert_end70:                                     ; preds = %assert_end68
  %.not85 = icmp eq float* %matmul_void_ptr79, null, !dbg !173
  br i1 %.not85, label %assert_fail71, label %assert_end72, !dbg !173, !prof !25

assert_fail71:                                    ; preds = %assert_end70
  %172 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !173, !tbaa !22
  tail call void %172(i8* getelementptr inbounds ([98 x i8], [98 x i8]* @.str.82, i64 0, i64 0)), !dbg !173
  br label %common.ret

assert_end72:                                     ; preds = %assert_end70
  tail call fastcc void @matmul_compute_(float* nonnull %matmul_void_ptr79, float* nonnull %x_void_ptr75, float* nonnull %w_void_ptr77), !dbg !173
  br label %common.ret
}

define dllexport i32 @relu(i8* noalias readonly %args, i32* noalias readonly %arg_type_ids, i32 %num_args, i8* noalias nocapture readnone %out_ret_value, i32* noalias nocapture readnone %out_ret_tcode, i8* noalias nocapture readnone %resource_handle) local_unnamed_addr #0 !dbg !278 {
entry:
  call void @llvm.dbg.value(metadata i8* %args, metadata !280, metadata !DIExpression()), !dbg !286
  call void @llvm.dbg.value(metadata i32* %arg_type_ids, metadata !281, metadata !DIExpression()), !dbg !286
  call void @llvm.dbg.value(metadata i32 %num_args, metadata !282, metadata !DIExpression()), !dbg !286
  call void @llvm.dbg.value(metadata i8* undef, metadata !283, metadata !DIExpression()), !dbg !286
  call void @llvm.dbg.value(metadata i32* undef, metadata !284, metadata !DIExpression()), !dbg !286
  call void @llvm.dbg.value(metadata i8* undef, metadata !285, metadata !DIExpression()), !dbg !286
  %0 = icmp eq i32 %num_args, 2, !dbg !286
  br i1 %0, label %assert_end, label %assert_fail, !dbg !286, !prof !21

common.ret:                                       ; preds = %assert_end48, %assert_fail47, %assert_fail45, %assert_fail43, %assert_fail41, %assert_fail39, %assert_fail35, %assert_fail33, %assert_fail31, %assert_fail29, %assert_fail27, %assert_fail25, %assert_fail23, %assert_fail21, %assert_fail19, %assert_fail17, %assert_fail15, %assert_fail13, %assert_fail11, %assert_fail9, %assert_fail7, %assert_fail5, %assert_fail3, %assert_fail1, %assert_fail
  %common.ret.op = phi i32 [ -1, %assert_fail ], [ -1, %assert_fail1 ], [ -1, %assert_fail3 ], [ -1, %assert_fail5 ], [ -1, %assert_fail7 ], [ -1, %assert_fail9 ], [ -1, %assert_fail11 ], [ -1, %assert_fail13 ], [ -1, %assert_fail15 ], [ -1, %assert_fail17 ], [ -1, %assert_fail19 ], [ -1, %assert_fail21 ], [ -1, %assert_fail23 ], [ -1, %assert_fail25 ], [ -1, %assert_fail27 ], [ -1, %assert_fail29 ], [ -1, %assert_fail31 ], [ -1, %assert_fail33 ], [ -1, %assert_fail35 ], [ -1, %assert_fail39 ], [ -1, %assert_fail41 ], [ -1, %assert_fail43 ], [ -1, %assert_fail45 ], [ -1, %assert_fail47 ], [ 0, %assert_end48 ]
  ret i32 %common.ret.op, !dbg !286

assert_fail:                                      ; preds = %entry
  %1 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !286, !tbaa !22
  tail call void %1(i8* getelementptr inbounds ([55 x i8], [55 x i8]* @.str.83, i64 0, i64 0)), !dbg !286
  br label %common.ret

assert_end:                                       ; preds = %entry
  %.not = icmp eq i8* %args, null, !dbg !286
  br i1 %.not, label %assert_fail1, label %assert_end2, !dbg !286, !prof !25

assert_fail1:                                     ; preds = %assert_end
  %2 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !286, !tbaa !22
  tail call void %2(i8* getelementptr inbounds ([73 x i8], [73 x i8]* @.str.84, i64 0, i64 0)), !dbg !286
  br label %common.ret

assert_end2:                                      ; preds = %assert_end
  %.not49 = icmp eq i32* %arg_type_ids, null, !dbg !286
  br i1 %.not49, label %assert_fail3, label %assert_end4, !dbg !286, !prof !25

assert_fail3:                                     ; preds = %assert_end2
  %3 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !286, !tbaa !22
  tail call void %3(i8* getelementptr inbounds ([75 x i8], [75 x i8]* @.str.85, i64 0, i64 0)), !dbg !286
  br label %common.ret

assert_end4:                                      ; preds = %assert_end2
  %var_gv1.code = load i32, i32* %arg_type_ids, align 4, !dbg !286, !tbaa !287
  call void @llvm.dbg.declare(metadata i32 %var_gv1.code, metadata !298, metadata !DIExpression()), !dbg !286
  call void @llvm.dbg.declare(metadata i32 %var_gv1.code, metadata !298, metadata !DIExpression()), !dbg !286
  switch i32 %var_gv1.code, label %assert_fail5 [
    i32 13, label %assert_end6
    i32 7, label %assert_end6
    i32 4, label %assert_end6
    i32 3, label %assert_end6
  ], !dbg !286

assert_fail5:                                     ; preds = %assert_end4
  %4 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !286, !tbaa !22
  tail call void %4(i8* getelementptr inbounds ([130 x i8], [130 x i8]* @.str.86, i64 0, i64 0)), !dbg !286
  br label %common.ret

assert_end6:                                      ; preds = %assert_end4, %assert_end4, %assert_end4, %assert_end4
  %5 = getelementptr inbounds i32, i32* %arg_type_ids, i64 1, !dbg !286
  %var_compute.code = load i32, i32* %5, align 4, !dbg !286, !tbaa !299
  call void @llvm.dbg.declare(metadata i32 %var_compute.code, metadata !301, metadata !DIExpression()), !dbg !286
  call void @llvm.dbg.declare(metadata i32 %var_compute.code, metadata !301, metadata !DIExpression()), !dbg !286
  switch i32 %var_compute.code, label %assert_fail7 [
    i32 13, label %assert_end8
    i32 7, label %assert_end8
    i32 4, label %assert_end8
    i32 3, label %assert_end8
  ], !dbg !286

assert_fail7:                                     ; preds = %assert_end6
  %6 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !286, !tbaa !22
  tail call void %6(i8* getelementptr inbounds ([146 x i8], [146 x i8]* @.str.87, i64 0, i64 0)), !dbg !286
  br label %common.ret

assert_end8:                                      ; preds = %assert_end6, %assert_end6, %assert_end6, %assert_end6
  %7 = bitcast i8* %args to i8**, !dbg !286
  %var_gv1 = load i8*, i8** %7, align 8, !dbg !286
  call void @llvm.dbg.declare(metadata i8* %var_gv1, metadata !302, metadata !DIExpression()), !dbg !286
  call void @llvm.dbg.declare(metadata i8* %var_gv1, metadata !302, metadata !DIExpression()), !dbg !286
  %8 = getelementptr inbounds i8, i8* %args, i64 8, !dbg !286
  %9 = bitcast i8* %8 to i8**, !dbg !286
  %var_compute = load i8*, i8** %9, align 8, !dbg !286
  call void @llvm.dbg.declare(metadata i8* %var_compute, metadata !303, metadata !DIExpression()), !dbg !286
  call void @llvm.dbg.declare(metadata i8* %var_compute, metadata !303, metadata !DIExpression()), !dbg !286
  %.not50 = icmp eq i8* %var_gv1, null, !dbg !286
  br i1 %.not50, label %assert_fail9, label %assert_end10, !dbg !286, !prof !25

assert_fail9:                                     ; preds = %assert_end8
  %10 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !286, !tbaa !22
  tail call void %10(i8* getelementptr inbounds ([99 x i8], [99 x i8]* @.str.88, i64 0, i64 0)), !dbg !286
  br label %common.ret

assert_end10:                                     ; preds = %assert_end8
  %11 = getelementptr inbounds i8, i8* %var_gv1, i64 16, !dbg !286
  %12 = bitcast i8* %11 to i32*, !dbg !286
  %13 = load i32, i32* %12, align 4, !dbg !286
  %14 = icmp eq i32 %13, 2, !dbg !286
  br i1 %14, label %assert_end12, label %assert_fail11, !dbg !286, !prof !21

assert_fail11:                                    ; preds = %assert_end10
  %15 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !286, !tbaa !22
  tail call void %15(i8* getelementptr inbounds ([101 x i8], [101 x i8]* @.str.89, i64 0, i64 0)), !dbg !286
  br label %common.ret

assert_end12:                                     ; preds = %assert_end10
  %16 = getelementptr inbounds i8, i8* %var_gv1, i64 24, !dbg !286
  %17 = bitcast i8* %16 to i64**, !dbg !286
  %relu.var_gv1.shape = load i64*, i64** %17, align 8, !dbg !286
  call void @llvm.dbg.declare(metadata i64* %relu.var_gv1.shape, metadata !304, metadata !DIExpression()), !dbg !286
  call void @llvm.dbg.declare(metadata i64* %relu.var_gv1.shape, metadata !304, metadata !DIExpression()), !dbg !286
  %18 = getelementptr inbounds i8, i8* %var_gv1, i64 32, !dbg !286
  %19 = bitcast i8* %18 to i64**, !dbg !286
  %relu.var_gv1.strides = load i64*, i64** %19, align 8, !dbg !286
  call void @llvm.dbg.declare(metadata i64* %relu.var_gv1.strides, metadata !305, metadata !DIExpression()), !dbg !286
  call void @llvm.dbg.declare(metadata i64* %relu.var_gv1.strides, metadata !305, metadata !DIExpression()), !dbg !286
  %20 = getelementptr inbounds i8, i8* %var_gv1, i64 12, !dbg !286
  %21 = bitcast i8* %20 to i32*, !dbg !286
  %dev_id = load i32, i32* %21, align 4, !dbg !286
  call void @llvm.dbg.declare(metadata i32 %dev_id, metadata !306, metadata !DIExpression()), !dbg !286
  call void @llvm.dbg.declare(metadata i32 %dev_id, metadata !306, metadata !DIExpression()), !dbg !286
  %22 = bitcast i8* %var_gv1 to float**, !dbg !286
  %gv1_void_ptr51 = load float*, float** %22, align 8, !dbg !286
  call void @llvm.dbg.declare(metadata float* %gv1_void_ptr51, metadata !307, metadata !DIExpression()), !dbg !286
  call void @llvm.dbg.declare(metadata float* %gv1_void_ptr51, metadata !307, metadata !DIExpression()), !dbg !286
  call void @llvm.assume(i1 true) [ "align"(float* %gv1_void_ptr51, i64 64) ], !dbg !286
  %.not52 = icmp eq i8* %var_compute, null, !dbg !286
  br i1 %.not52, label %assert_fail13, label %assert_end14, !dbg !286, !prof !25

assert_fail13:                                    ; preds = %assert_end12
  %23 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !286, !tbaa !22
  tail call void %23(i8* getelementptr inbounds ([107 x i8], [107 x i8]* @.str.90, i64 0, i64 0)), !dbg !286
  br label %common.ret

assert_end14:                                     ; preds = %assert_end12
  %24 = getelementptr inbounds i8, i8* %var_compute, i64 16, !dbg !286
  %25 = bitcast i8* %24 to i32*, !dbg !286
  %26 = load i32, i32* %25, align 4, !dbg !286
  %27 = icmp eq i32 %26, 2, !dbg !286
  br i1 %27, label %assert_end16, label %assert_fail15, !dbg !286, !prof !21

assert_fail15:                                    ; preds = %assert_end14
  %28 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !286, !tbaa !22
  tail call void %28(i8* getelementptr inbounds ([109 x i8], [109 x i8]* @.str.91, i64 0, i64 0)), !dbg !286
  br label %common.ret

assert_end16:                                     ; preds = %assert_end14
  %29 = getelementptr inbounds i8, i8* %var_compute, i64 24, !dbg !286
  %30 = bitcast i8* %29 to i64**, !dbg !286
  %relu.var_compute.shape = load i64*, i64** %30, align 8, !dbg !286
  call void @llvm.dbg.declare(metadata i64* %relu.var_compute.shape, metadata !308, metadata !DIExpression()), !dbg !286
  call void @llvm.dbg.declare(metadata i64* %relu.var_compute.shape, metadata !308, metadata !DIExpression()), !dbg !286
  %31 = getelementptr inbounds i8, i8* %var_compute, i64 32, !dbg !286
  %32 = bitcast i8* %31 to i64**, !dbg !286
  %relu.var_compute.strides = load i64*, i64** %32, align 8, !dbg !286
  call void @llvm.dbg.declare(metadata i64* %relu.var_compute.strides, metadata !309, metadata !DIExpression()), !dbg !286
  call void @llvm.dbg.declare(metadata i64* %relu.var_compute.strides, metadata !309, metadata !DIExpression()), !dbg !286
  %33 = bitcast i8* %var_compute to float**, !dbg !286
  %compute_void_ptr53 = load float*, float** %33, align 8, !dbg !286
  call void @llvm.dbg.declare(metadata float* %compute_void_ptr53, metadata !310, metadata !DIExpression()), !dbg !286
  call void @llvm.dbg.declare(metadata float* %compute_void_ptr53, metadata !310, metadata !DIExpression()), !dbg !286
  call void @llvm.assume(i1 true) [ "align"(float* %compute_void_ptr53, i64 64) ], !dbg !286
  %34 = getelementptr inbounds i8, i8* %var_gv1, i64 22, !dbg !286
  %35 = bitcast i8* %34 to i16*, !dbg !286
  %36 = load i16, i16* %35, align 2, !dbg !286
  %37 = icmp eq i16 %36, 1, !dbg !286
  %38 = getelementptr inbounds i8, i8* %var_gv1, i64 21, !dbg !286
  %39 = load i8, i8* %38, align 1, !dbg !286
  %40 = icmp eq i8 %39, 32, !dbg !286
  %41 = getelementptr inbounds i8, i8* %var_gv1, i64 20, !dbg !286
  %42 = load i8, i8* %41, align 1, !dbg !286
  %43 = icmp eq i8 %42, 2, !dbg !286
  %44 = and i1 %40, %43, !dbg !286
  %45 = and i1 %37, %44, !dbg !286
  br i1 %45, label %assert_end18, label %assert_fail17, !dbg !286, !prof !21

assert_fail17:                                    ; preds = %assert_end16
  %46 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !286, !tbaa !22
  tail call void %46(i8* getelementptr inbounds ([235 x i8], [235 x i8]* @.str.92, i64 0, i64 0)), !dbg !286
  br label %common.ret

assert_end18:                                     ; preds = %assert_end16
  %47 = load i64, i64* %relu.var_gv1.shape, align 8, !dbg !286, !tbaa !311
  %48 = icmp eq i64 %47, 2, !dbg !286
  br i1 %48, label %assert_end20, label %assert_fail19, !dbg !286, !prof !21

assert_fail19:                                    ; preds = %assert_end18
  %49 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !286, !tbaa !22
  tail call void %49(i8* getelementptr inbounds ([148 x i8], [148 x i8]* @.str.93, i64 0, i64 0)), !dbg !286
  br label %common.ret

assert_end20:                                     ; preds = %assert_end18
  %50 = getelementptr inbounds i64, i64* %relu.var_gv1.shape, i64 1, !dbg !286
  %51 = load i64, i64* %50, align 8, !dbg !286, !tbaa !321
  %52 = icmp eq i64 %51, 2, !dbg !286
  br i1 %52, label %assert_end22, label %assert_fail21, !dbg !286, !prof !21

assert_fail21:                                    ; preds = %assert_end20
  %53 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !286, !tbaa !22
  tail call void %53(i8* getelementptr inbounds ([148 x i8], [148 x i8]* @.str.94, i64 0, i64 0)), !dbg !286
  br label %common.ret

assert_end22:                                     ; preds = %assert_end20
  %.not54 = icmp eq i64* %relu.var_gv1.strides, null, !dbg !286
  br i1 %.not54, label %if_end, label %if_then, !dbg !286, !prof !25

if_then:                                          ; preds = %assert_end22
  %54 = load i64, i64* %relu.var_gv1.strides, align 8, !dbg !286, !tbaa !323
  %55 = icmp eq i64 %54, 2, !dbg !286
  %56 = getelementptr inbounds i64, i64* %relu.var_gv1.strides, i64 1, !dbg !286
  %57 = load i64, i64* %56, align 8, !dbg !286, !tbaa !333
  %58 = icmp eq i64 %57, 1, !dbg !286
  %59 = and i1 %55, %58, !dbg !286
  br i1 %59, label %if_end, label %assert_fail23, !dbg !286, !prof !21

if_end:                                           ; preds = %if_then, %assert_end22
  %60 = getelementptr inbounds i8, i8* %var_gv1, i64 40, !dbg !286
  %61 = bitcast i8* %60 to i64*, !dbg !286
  %62 = load i64, i64* %61, align 8, !dbg !286
  %63 = icmp eq i64 %62, 0, !dbg !286
  br i1 %63, label %assert_end26, label %assert_fail25, !dbg !286, !prof !21

assert_fail23:                                    ; preds = %if_then
  %64 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !286, !tbaa !22
  tail call void %64(i8* getelementptr inbounds ([145 x i8], [145 x i8]* @.str.95, i64 0, i64 0)), !dbg !286
  br label %common.ret

assert_fail25:                                    ; preds = %if_end
  %65 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !286, !tbaa !22
  tail call void %65(i8* getelementptr inbounds ([193 x i8], [193 x i8]* @.str.96, i64 0, i64 0)), !dbg !286
  br label %common.ret

assert_end26:                                     ; preds = %if_end
  %66 = getelementptr inbounds i8, i8* %var_gv1, i64 8, !dbg !286
  %67 = bitcast i8* %66 to i32*, !dbg !286
  %68 = load i32, i32* %67, align 4, !dbg !286
  %69 = icmp eq i32 %68, 1, !dbg !286
  br i1 %69, label %assert_end28, label %assert_fail27, !dbg !286, !prof !21

assert_fail27:                                    ; preds = %assert_end26
  %70 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !286, !tbaa !22
  tail call void %70(i8* getelementptr inbounds ([173 x i8], [173 x i8]* @.str.97, i64 0, i64 0)), !dbg !286
  br label %common.ret

assert_end28:                                     ; preds = %assert_end26
  %.not55 = icmp eq float* %gv1_void_ptr51, null, !dbg !286
  br i1 %.not55, label %assert_fail29, label %assert_end30, !dbg !286, !prof !25

assert_fail29:                                    ; preds = %assert_end28
  %71 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !286, !tbaa !22
  tail call void %71(i8* getelementptr inbounds ([90 x i8], [90 x i8]* @.str.98, i64 0, i64 0)), !dbg !286
  br label %common.ret

assert_end30:                                     ; preds = %assert_end28
  %72 = getelementptr inbounds i8, i8* %var_compute, i64 22, !dbg !286
  %73 = bitcast i8* %72 to i16*, !dbg !286
  %74 = load i16, i16* %73, align 2, !dbg !286
  %75 = icmp eq i16 %74, 1, !dbg !286
  %76 = getelementptr inbounds i8, i8* %var_compute, i64 21, !dbg !286
  %77 = load i8, i8* %76, align 1, !dbg !286
  %78 = icmp eq i8 %77, 32, !dbg !286
  %79 = getelementptr inbounds i8, i8* %var_compute, i64 20, !dbg !286
  %80 = load i8, i8* %79, align 1, !dbg !286
  %81 = icmp eq i8 %80, 2, !dbg !286
  %82 = and i1 %78, %81, !dbg !286
  %83 = and i1 %75, %82, !dbg !286
  br i1 %83, label %assert_end32, label %assert_fail31, !dbg !286, !prof !21

assert_fail31:                                    ; preds = %assert_end30
  %84 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !286, !tbaa !22
  tail call void %84(i8* getelementptr inbounds ([251 x i8], [251 x i8]* @.str.99, i64 0, i64 0)), !dbg !286
  br label %common.ret

assert_end32:                                     ; preds = %assert_end30
  %85 = load i64, i64* %relu.var_compute.shape, align 8, !dbg !286, !tbaa !335
  %86 = icmp eq i64 %85, 2, !dbg !286
  br i1 %86, label %assert_end34, label %assert_fail33, !dbg !286, !prof !21

assert_fail33:                                    ; preds = %assert_end32
  %87 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !286, !tbaa !22
  tail call void %87(i8* getelementptr inbounds ([160 x i8], [160 x i8]* @.str.100, i64 0, i64 0)), !dbg !286
  br label %common.ret

assert_end34:                                     ; preds = %assert_end32
  %88 = getelementptr inbounds i64, i64* %relu.var_compute.shape, i64 1, !dbg !286
  %89 = load i64, i64* %88, align 8, !dbg !286, !tbaa !345
  %90 = icmp eq i64 %89, 2, !dbg !286
  br i1 %90, label %assert_end36, label %assert_fail35, !dbg !286, !prof !21

assert_fail35:                                    ; preds = %assert_end34
  %91 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !286, !tbaa !22
  tail call void %91(i8* getelementptr inbounds ([160 x i8], [160 x i8]* @.str.101, i64 0, i64 0)), !dbg !286
  br label %common.ret

assert_end36:                                     ; preds = %assert_end34
  %.not56 = icmp eq i64* %relu.var_compute.strides, null, !dbg !286
  br i1 %.not56, label %if_end38, label %if_then37, !dbg !286, !prof !25

if_then37:                                        ; preds = %assert_end36
  %92 = load i64, i64* %relu.var_compute.strides, align 8, !dbg !286, !tbaa !347
  %93 = icmp eq i64 %92, 2, !dbg !286
  %94 = getelementptr inbounds i64, i64* %relu.var_compute.strides, i64 1, !dbg !286
  %95 = load i64, i64* %94, align 8, !dbg !286, !tbaa !357
  %96 = icmp eq i64 %95, 1, !dbg !286
  %97 = and i1 %93, %96, !dbg !286
  br i1 %97, label %if_end38, label %assert_fail39, !dbg !286, !prof !21

if_end38:                                         ; preds = %if_then37, %assert_end36
  %98 = getelementptr inbounds i8, i8* %var_compute, i64 40, !dbg !286
  %99 = bitcast i8* %98 to i64*, !dbg !286
  %100 = load i64, i64* %99, align 8, !dbg !286
  %101 = icmp eq i64 %100, 0, !dbg !286
  br i1 %101, label %assert_end42, label %assert_fail41, !dbg !286, !prof !21

assert_fail39:                                    ; preds = %if_then37
  %102 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !286, !tbaa !22
  tail call void %102(i8* getelementptr inbounds ([157 x i8], [157 x i8]* @.str.102, i64 0, i64 0)), !dbg !286
  br label %common.ret

assert_fail41:                                    ; preds = %if_end38
  %103 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !286, !tbaa !22
  tail call void %103(i8* getelementptr inbounds ([205 x i8], [205 x i8]* @.str.103, i64 0, i64 0)), !dbg !286
  br label %common.ret

assert_end42:                                     ; preds = %if_end38
  %104 = getelementptr inbounds i8, i8* %var_compute, i64 8, !dbg !286
  %105 = bitcast i8* %104 to i32*, !dbg !286
  %106 = load i32, i32* %105, align 4, !dbg !286
  %107 = icmp eq i32 %106, 1, !dbg !286
  br i1 %107, label %assert_end44, label %assert_fail43, !dbg !286, !prof !21

assert_fail43:                                    ; preds = %assert_end42
  %108 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !286, !tbaa !22
  tail call void %108(i8* getelementptr inbounds ([185 x i8], [185 x i8]* @.str.104, i64 0, i64 0)), !dbg !286
  br label %common.ret

assert_end44:                                     ; preds = %assert_end42
  %109 = getelementptr inbounds i8, i8* %var_compute, i64 12, !dbg !286
  %110 = bitcast i8* %109 to i32*, !dbg !286
  %111 = load i32, i32* %110, align 4, !dbg !286
  %112 = icmp eq i32 %dev_id, %111, !dbg !286
  br i1 %112, label %assert_end46, label %assert_fail45, !dbg !286, !prof !21

assert_fail45:                                    ; preds = %assert_end44
  %113 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !286, !tbaa !22
  tail call void %113(i8* getelementptr inbounds ([191 x i8], [191 x i8]* @.str.105, i64 0, i64 0)), !dbg !286
  br label %common.ret

assert_end46:                                     ; preds = %assert_end44
  %.not57 = icmp eq float* %compute_void_ptr53, null, !dbg !286
  br i1 %.not57, label %assert_fail47, label %assert_end48, !dbg !286, !prof !25

assert_fail47:                                    ; preds = %assert_end46
  %114 = load void (i8*)*, void (i8*)** @__TVMAPISetLastError, align 8, !dbg !286, !tbaa !22
  tail call void %114(i8* getelementptr inbounds ([98 x i8], [98 x i8]* @.str.106, i64 0, i64 0)), !dbg !286
  br label %common.ret

assert_end48:                                     ; preds = %assert_end46
  tail call fastcc void @relu_compute_(float* nonnull %compute_void_ptr53, float* nonnull %gv1_void_ptr51), !dbg !286
  br label %common.ret
}

; Function Attrs: mustprogress nofree nosync nounwind readnone speculatable willreturn
declare void @llvm.dbg.declare(metadata, metadata, metadata) #1

; Function Attrs: noinline
define internal fastcc i32 @__vmtir__main_compute_(i8* noalias %r, i8* noalias %stack_value, i32* noalias %stack_tcode, i8* noalias %c, i8* noalias %ctx_ptr) unnamed_addr #2 !dbg !359 {
entry:
  call void @llvm.dbg.value(metadata i8* %r, metadata !363, metadata !DIExpression()), !dbg !368
  call void @llvm.dbg.value(metadata i8* %stack_value, metadata !364, metadata !DIExpression()), !dbg !368
  call void @llvm.dbg.value(metadata i32* %stack_tcode, metadata !365, metadata !DIExpression()), !dbg !368
  call void @llvm.dbg.value(metadata i8* %c, metadata !366, metadata !DIExpression()), !dbg !368
  call void @llvm.dbg.value(metadata i8* %ctx_ptr, metadata !367, metadata !DIExpression()), !dbg !368
  %0 = alloca i8*, align 8, !dbg !368
  %1 = alloca i8*, align 8, !dbg !368
  %2 = alloca i8*, align 8, !dbg !368
  %3 = alloca i8*, align 8, !dbg !368
  %4 = alloca i8*, align 8, !dbg !368
  %5 = alloca i8*, align 8, !dbg !368
  %6 = alloca i8*, align 8, !dbg !368
  %7 = alloca i8*, align 8, !dbg !368
  %8 = alloca i8*, align 8, !dbg !368
  %9 = alloca i8*, align 8, !dbg !368
  %10 = alloca i8*, align 8, !dbg !368
  %11 = alloca i8*, align 8, !dbg !368
  %12 = alloca i8*, align 8, !dbg !368
  %13 = alloca i8*, align 8, !dbg !368
  %14 = alloca i8*, align 8, !dbg !368
  %15 = alloca i8*, align 8, !dbg !368
  %16 = alloca i8*, align 8, !dbg !368
  %17 = alloca i8*, align 8, !dbg !368
  %18 = tail call i32 @TVMBackendAnyListSetPackedArg(i8* %r, i32 0, i8* %stack_value, i32* %stack_tcode, i32 0), !dbg !368
  %19 = getelementptr inbounds i8, i8* %stack_value, i64 8, !dbg !368
  %20 = bitcast i8* %19 to i64*, !dbg !368
  store i64 2, i64* %20, align 8, !dbg !368
  %21 = getelementptr inbounds i32, i32* %stack_tcode, i64 1, !dbg !368
  store i32 0, i32* %21, align 4, !dbg !368, !tbaa !369
  %22 = tail call i32 @TVMBackendAnyListSetPackedArg(i8* %c, i32 0, i8* %stack_value, i32* %stack_tcode, i32 2), !dbg !368
  %23 = tail call i32 @TVMBackendAnyListSetPackedArg(i8* %c, i32 1, i8* %stack_value, i32* %stack_tcode, i32 3), !dbg !368
  %24 = bitcast i8* %stack_value to %0*, !dbg !368
  %25 = getelementptr inbounds i8, i8* %stack_value, i64 32, !dbg !368
  %26 = bitcast i8* %25 to %0*, !dbg !368
  %27 = getelementptr inbounds i32, i32* %stack_tcode, i64 4, !dbg !368
  %28 = load i32 (i8*, %0*, i32*, i32, %0*, i32*)*, i32 (i8*, %0*, i32*, i32, %0*, i32*)** @__TVMFuncCall, align 8, !dbg !368, !tbaa !22
  %29 = load i8*, i8** @.tvm_func.vm.builtin.check_tensor_info, align 8, !dbg !368
  %.not = icmp eq i8* %29, null, !dbg !368
  br i1 %.not, label %handle_init, label %handle_init_end, !dbg !368, !prof !25

handle_init:                                      ; preds = %entry
  %30 = load i8*, i8** @__tvm_module_ctx, align 8, !dbg !368, !tbaa !22
  %31 = load i32 (i8*, i8*, i8**)*, i32 (i8*, i8*, i8**)** @__TVMBackendGetFuncFromEnv, align 8, !dbg !368, !tbaa !22
  %32 = call i32 %31(i8* %30, i8* getelementptr inbounds ([29 x i8], [29 x i8]* @.str.7, i64 0, i64 0), i8** nonnull %17), !dbg !368
  %33 = icmp eq i32 %32, 0, !dbg !368
  br i1 %33, label %call_end, label %common.ret, !dbg !368, !prof !21

handle_init_end:                                  ; preds = %call_end, %entry
  %34 = phi i8* [ %29, %entry ], [ %37, %call_end ], !dbg !368
  %35 = call i32 %28(i8* %34, %0* nonnull %24, i32* nonnull %stack_tcode, i32 4, %0* nonnull %26, i32* nonnull %27), !dbg !368
  %36 = icmp eq i32 %35, 0, !dbg !368
  br i1 %36, label %call_end2, label %common.ret, !dbg !368, !prof !21

common.ret:                                       ; preds = %handle_init_end121, %handle_init120, %handle_init_end115, %handle_init114, %handle_init_end109, %handle_init108, %call_end105, %handle_init_end101, %handle_init100, %handle_init_end95, %handle_init94, %handle_init_end89, %handle_init88, %call_end82, %handle_init_end78, %handle_init77, %handle_init_end72, %handle_init71, %handle_init_end66, %handle_init65, %call_end59, %handle_init_end55, %handle_init54, %handle_init_end49, %handle_init48, %handle_init_end43, %handle_init42, %handle_init_end34, %handle_init33, %handle_init_end25, %handle_init24, %handle_init_end16, %handle_init15, %handle_init_end10, %handle_init9, %handle_init_end4, %handle_init3, %handle_init_end, %handle_init, %call_end125
  %common.ret.op = phi i32 [ 0, %call_end125 ], [ %32, %handle_init ], [ %35, %handle_init_end ], [ %45, %handle_init3 ], [ %48, %handle_init_end4 ], [ %58, %handle_init9 ], [ %61, %handle_init_end10 ], [ %87, %handle_init15 ], [ %90, %handle_init_end16 ], [ %102, %handle_init24 ], [ %105, %handle_init_end25 ], [ %117, %handle_init33 ], [ %120, %handle_init_end34 ], [ %133, %handle_init42 ], [ %136, %handle_init_end43 ], [ %147, %handle_init48 ], [ %150, %handle_init_end49 ], [ %158, %handle_init54 ], [ %161, %handle_init_end55 ], [ %168, %call_end59 ], [ %177, %handle_init65 ], [ %180, %handle_init_end66 ], [ %191, %handle_init71 ], [ %194, %handle_init_end72 ], [ %202, %handle_init77 ], [ %205, %handle_init_end78 ], [ -1, %call_end82 ], [ %221, %handle_init88 ], [ %224, %handle_init_end89 ], [ %235, %handle_init94 ], [ %238, %handle_init_end95 ], [ %246, %handle_init100 ], [ %249, %handle_init_end101 ], [ -1, %call_end105 ], [ %262, %handle_init108 ], [ %265, %handle_init_end109 ], [ %275, %handle_init114 ], [ %278, %handle_init_end115 ], [ %287, %handle_init120 ], [ %290, %handle_init_end121 ]
  ret i32 %common.ret.op, !dbg !368

call_end:                                         ; preds = %handle_init
  %37 = load i8*, i8** %17, align 8, !dbg !368
  store i8* %37, i8** @.tvm_func.vm.builtin.check_tensor_info, align 8, !dbg !368
  br label %handle_init_end, !dbg !368

call_end2:                                        ; preds = %handle_init_end
  %38 = call i32 @TVMBackendAnyListSetPackedArg(i8* %r, i32 1, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 0), !dbg !368
  store i64 2, i64* %20, align 8, !dbg !368
  store i32 0, i32* %21, align 4, !dbg !368, !tbaa !369
  %39 = call i32 @TVMBackendAnyListSetPackedArg(i8* %c, i32 2, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 2), !dbg !368
  %40 = call i32 @TVMBackendAnyListSetPackedArg(i8* %c, i32 3, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 3), !dbg !368
  %41 = load i32 (i8*, %0*, i32*, i32, %0*, i32*)*, i32 (i8*, %0*, i32*, i32, %0*, i32*)** @__TVMFuncCall, align 8, !dbg !368, !tbaa !22
  %42 = load i8*, i8** @.tvm_func.vm.builtin.check_tensor_info, align 8, !dbg !368
  %.not182 = icmp eq i8* %42, null, !dbg !368
  br i1 %.not182, label %handle_init3, label %handle_init_end4, !dbg !368, !prof !25

handle_init3:                                     ; preds = %call_end2
  %43 = load i8*, i8** @__tvm_module_ctx, align 8, !dbg !368, !tbaa !22
  %44 = load i32 (i8*, i8*, i8**)*, i32 (i8*, i8*, i8**)** @__TVMBackendGetFuncFromEnv, align 8, !dbg !368, !tbaa !22
  %45 = call i32 %44(i8* %43, i8* getelementptr inbounds ([29 x i8], [29 x i8]* @.str.7, i64 0, i64 0), i8** nonnull %16), !dbg !368
  %46 = icmp eq i32 %45, 0, !dbg !368
  br i1 %46, label %call_end6, label %common.ret, !dbg !368, !prof !21

handle_init_end4:                                 ; preds = %call_end6, %call_end2
  %47 = phi i8* [ %42, %call_end2 ], [ %50, %call_end6 ], !dbg !368
  %48 = call i32 %41(i8* %47, %0* nonnull %24, i32* nonnull %stack_tcode, i32 4, %0* nonnull %26, i32* nonnull %27), !dbg !368
  %49 = icmp eq i32 %48, 0, !dbg !368
  br i1 %49, label %call_end8, label %common.ret, !dbg !368, !prof !21

call_end6:                                        ; preds = %handle_init3
  %50 = load i8*, i8** %16, align 8, !dbg !368
  store i8* %50, i8** @.tvm_func.vm.builtin.check_tensor_info, align 8, !dbg !368
  br label %handle_init_end4, !dbg !368

call_end8:                                        ; preds = %handle_init_end4
  %51 = call i32 @TVMBackendAnyListSetPackedArg(i8* %r, i32 2, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 0), !dbg !368
  store i64 1, i64* %20, align 8, !dbg !368
  store i32 0, i32* %21, align 4, !dbg !368, !tbaa !369
  %52 = call i32 @TVMBackendAnyListSetPackedArg(i8* %c, i32 4, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 2), !dbg !368
  %53 = call i32 @TVMBackendAnyListSetPackedArg(i8* %c, i32 5, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 3), !dbg !368
  %54 = load i32 (i8*, %0*, i32*, i32, %0*, i32*)*, i32 (i8*, %0*, i32*, i32, %0*, i32*)** @__TVMFuncCall, align 8, !dbg !368, !tbaa !22
  %55 = load i8*, i8** @.tvm_func.vm.builtin.check_tensor_info, align 8, !dbg !368
  %.not183 = icmp eq i8* %55, null, !dbg !368
  br i1 %.not183, label %handle_init9, label %handle_init_end10, !dbg !368, !prof !25

handle_init9:                                     ; preds = %call_end8
  %56 = load i8*, i8** @__tvm_module_ctx, align 8, !dbg !368, !tbaa !22
  %57 = load i32 (i8*, i8*, i8**)*, i32 (i8*, i8*, i8**)** @__TVMBackendGetFuncFromEnv, align 8, !dbg !368, !tbaa !22
  %58 = call i32 %57(i8* %56, i8* getelementptr inbounds ([29 x i8], [29 x i8]* @.str.7, i64 0, i64 0), i8** nonnull %15), !dbg !368
  %59 = icmp eq i32 %58, 0, !dbg !368
  br i1 %59, label %call_end12, label %common.ret, !dbg !368, !prof !21

handle_init_end10:                                ; preds = %call_end12, %call_end8
  %60 = phi i8* [ %55, %call_end8 ], [ %63, %call_end12 ], !dbg !368
  %61 = call i32 %54(i8* %60, %0* nonnull %24, i32* nonnull %stack_tcode, i32 4, %0* nonnull %26, i32* nonnull %27), !dbg !368
  %62 = icmp eq i32 %61, 0, !dbg !368
  br i1 %62, label %call_end14, label %common.ret, !dbg !368, !prof !21

call_end12:                                       ; preds = %handle_init9
  %63 = load i8*, i8** %15, align 8, !dbg !368
  store i8* %63, i8** @.tvm_func.vm.builtin.check_tensor_info, align 8, !dbg !368
  br label %handle_init_end10, !dbg !368

call_end14:                                       ; preds = %handle_init_end10
  %64 = call i32 @TVMBackendAnyListSetPackedArg(i8* %r, i32 0, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 0), !dbg !368
  %65 = bitcast i8* %19 to %0*, !dbg !368
  %66 = bitcast i8* %19 to i8**, !dbg !368
  store i8* null, i8** %66, align 8, !dbg !368
  %67 = getelementptr inbounds i8, i8* %stack_value, i64 16, !dbg !368
  %68 = bitcast i8* %67 to i64*, !dbg !368
  %69 = getelementptr inbounds i32, i32* %stack_tcode, i64 2, !dbg !368
  %70 = bitcast i8* %67 to <2 x i64>*, !dbg !368
  store <2 x i64> <i64 2, i64 0>, <2 x i64>* %70, align 8, !dbg !368
  %71 = bitcast i8* %25 to i64*, !dbg !368
  %72 = bitcast i32* %21 to <4 x i32>*, !dbg !368
  store <4 x i32> <i32 4, i32 0, i32 0, i32 0>, <4 x i32>* %72, align 4, !dbg !368, !tbaa !380
  %73 = getelementptr inbounds i8, i8* %stack_value, i64 40, !dbg !368
  %74 = bitcast i8* %25 to <2 x i64>*, !dbg !368
  store <2 x i64> <i64 2, i64 0>, <2 x i64>* %74, align 8, !dbg !368
  %75 = getelementptr inbounds i32, i32* %stack_tcode, i64 5, !dbg !368
  store i32 0, i32* %75, align 4, !dbg !368, !tbaa !381
  %76 = getelementptr inbounds i8, i8* %stack_value, i64 48, !dbg !368
  %77 = bitcast i8* %76 to i64*, !dbg !368
  store i64 3, i64* %77, align 8, !dbg !368
  %78 = getelementptr inbounds i32, i32* %stack_tcode, i64 6, !dbg !368
  store i32 0, i32* %78, align 4, !dbg !368, !tbaa !385
  %79 = call i32 @TVMBackendAnyListSetPackedArg(i8* %c, i32 1, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 7), !dbg !368
  %80 = getelementptr inbounds i8, i8* %stack_value, i64 64, !dbg !368
  %81 = bitcast i8* %80 to %0*, !dbg !368
  %82 = getelementptr inbounds i32, i32* %stack_tcode, i64 8, !dbg !368
  %83 = load i32 (i8*, %0*, i32*, i32, %0*, i32*)*, i32 (i8*, %0*, i32*, i32, %0*, i32*)** @__TVMFuncCall, align 8, !dbg !368, !tbaa !22
  %84 = load i8*, i8** @.tvm_func.vm.builtin.match_shape, align 8, !dbg !368
  %.not184 = icmp eq i8* %84, null, !dbg !368
  br i1 %.not184, label %handle_init15, label %handle_init_end16, !dbg !368, !prof !25

handle_init15:                                    ; preds = %call_end14
  %85 = load i8*, i8** @__tvm_module_ctx, align 8, !dbg !368, !tbaa !22
  %86 = load i32 (i8*, i8*, i8**)*, i32 (i8*, i8*, i8**)** @__TVMBackendGetFuncFromEnv, align 8, !dbg !368, !tbaa !22
  %87 = call i32 %86(i8* %85, i8* getelementptr inbounds ([23 x i8], [23 x i8]* @.str.8, i64 0, i64 0), i8** nonnull %14), !dbg !368
  %88 = icmp eq i32 %87, 0, !dbg !368
  br i1 %88, label %call_end18, label %common.ret, !dbg !368, !prof !21

handle_init_end16:                                ; preds = %call_end18, %call_end14
  %89 = phi i8* [ %84, %call_end14 ], [ %92, %call_end18 ], !dbg !368
  %90 = call i32 %83(i8* %89, %0* nonnull %24, i32* nonnull %stack_tcode, i32 8, %0* nonnull %81, i32* nonnull %82), !dbg !368
  %91 = icmp eq i32 %90, 0, !dbg !368
  br i1 %91, label %call_end20, label %common.ret, !dbg !368, !prof !21

call_end18:                                       ; preds = %handle_init15
  %92 = load i8*, i8** %14, align 8, !dbg !368
  store i8* %92, i8** @.tvm_func.vm.builtin.match_shape, align 8, !dbg !368
  br label %handle_init_end16, !dbg !368

call_end20:                                       ; preds = %handle_init_end16
  %93 = call i32 @TVMBackendAnyListSetPackedArg(i8* %r, i32 1, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 0), !dbg !368
  store i8* null, i8** %66, align 8, !dbg !368
  %94 = bitcast i8* %67 to <2 x i64>*, !dbg !368
  store <2 x i64> <i64 2, i64 0>, <2 x i64>* %94, align 8, !dbg !368
  %95 = bitcast i32* %21 to <4 x i32>*, !dbg !368
  store <4 x i32> <i32 4, i32 0, i32 0, i32 0>, <4 x i32>* %95, align 4, !dbg !368, !tbaa !380
  %96 = bitcast i8* %25 to <2 x i64>*, !dbg !368
  store <2 x i64> <i64 3, i64 0>, <2 x i64>* %96, align 8, !dbg !368
  store i32 0, i32* %75, align 4, !dbg !368, !tbaa !381
  store i64 2, i64* %77, align 8, !dbg !368
  store i32 0, i32* %78, align 4, !dbg !368, !tbaa !385
  %97 = call i32 @TVMBackendAnyListSetPackedArg(i8* %c, i32 3, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 7), !dbg !368
  %98 = load i32 (i8*, %0*, i32*, i32, %0*, i32*)*, i32 (i8*, %0*, i32*, i32, %0*, i32*)** @__TVMFuncCall, align 8, !dbg !368, !tbaa !22
  %99 = load i8*, i8** @.tvm_func.vm.builtin.match_shape, align 8, !dbg !368
  %.not185 = icmp eq i8* %99, null, !dbg !368
  br i1 %.not185, label %handle_init24, label %handle_init_end25, !dbg !368, !prof !25

handle_init24:                                    ; preds = %call_end20
  %100 = load i8*, i8** @__tvm_module_ctx, align 8, !dbg !368, !tbaa !22
  %101 = load i32 (i8*, i8*, i8**)*, i32 (i8*, i8*, i8**)** @__TVMBackendGetFuncFromEnv, align 8, !dbg !368, !tbaa !22
  %102 = call i32 %101(i8* %100, i8* getelementptr inbounds ([23 x i8], [23 x i8]* @.str.8, i64 0, i64 0), i8** nonnull %13), !dbg !368
  %103 = icmp eq i32 %102, 0, !dbg !368
  br i1 %103, label %call_end27, label %common.ret, !dbg !368, !prof !21

handle_init_end25:                                ; preds = %call_end27, %call_end20
  %104 = phi i8* [ %99, %call_end20 ], [ %107, %call_end27 ], !dbg !368
  %105 = call i32 %98(i8* %104, %0* nonnull %24, i32* nonnull %stack_tcode, i32 8, %0* nonnull %81, i32* nonnull %82), !dbg !368
  %106 = icmp eq i32 %105, 0, !dbg !368
  br i1 %106, label %call_end29, label %common.ret, !dbg !368, !prof !21

call_end27:                                       ; preds = %handle_init24
  %107 = load i8*, i8** %13, align 8, !dbg !368
  store i8* %107, i8** @.tvm_func.vm.builtin.match_shape, align 8, !dbg !368
  br label %handle_init_end25, !dbg !368

call_end29:                                       ; preds = %handle_init_end25
  %108 = call i32 @TVMBackendAnyListSetPackedArg(i8* %r, i32 2, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 0), !dbg !368
  store i8* null, i8** %66, align 8, !dbg !368
  %109 = bitcast i8* %67 to <2 x i64>*, !dbg !368
  store <2 x i64> <i64 1, i64 0>, <2 x i64>* %109, align 8, !dbg !368
  store i64 2, i64* %71, align 8, !dbg !368
  %110 = bitcast i32* %21 to <4 x i32>*, !dbg !368
  store <4 x i32> <i32 4, i32 0, i32 0, i32 0>, <4 x i32>* %110, align 4, !dbg !368, !tbaa !380
  %111 = call i32 @TVMBackendAnyListSetPackedArg(i8* %c, i32 5, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 5), !dbg !368
  %112 = bitcast i8* %76 to %0*, !dbg !368
  %113 = load i32 (i8*, %0*, i32*, i32, %0*, i32*)*, i32 (i8*, %0*, i32*, i32, %0*, i32*)** @__TVMFuncCall, align 8, !dbg !368, !tbaa !22
  %114 = load i8*, i8** @.tvm_func.vm.builtin.match_shape, align 8, !dbg !368
  %.not186 = icmp eq i8* %114, null, !dbg !368
  br i1 %.not186, label %handle_init33, label %handle_init_end34, !dbg !368, !prof !25

handle_init33:                                    ; preds = %call_end29
  %115 = load i8*, i8** @__tvm_module_ctx, align 8, !dbg !368, !tbaa !22
  %116 = load i32 (i8*, i8*, i8**)*, i32 (i8*, i8*, i8**)** @__TVMBackendGetFuncFromEnv, align 8, !dbg !368, !tbaa !22
  %117 = call i32 %116(i8* %115, i8* getelementptr inbounds ([23 x i8], [23 x i8]* @.str.8, i64 0, i64 0), i8** nonnull %12), !dbg !368
  %118 = icmp eq i32 %117, 0, !dbg !368
  br i1 %118, label %call_end36, label %common.ret, !dbg !368, !prof !21

handle_init_end34:                                ; preds = %call_end36, %call_end29
  %119 = phi i8* [ %114, %call_end29 ], [ %122, %call_end36 ], !dbg !368
  %120 = call i32 %113(i8* %119, %0* nonnull %24, i32* nonnull %stack_tcode, i32 6, %0* nonnull %112, i32* nonnull %78), !dbg !368
  %121 = icmp eq i32 %120, 0, !dbg !368
  br i1 %121, label %call_end38, label %common.ret, !dbg !368, !prof !21

call_end36:                                       ; preds = %handle_init33
  %122 = load i8*, i8** %12, align 8, !dbg !368
  store i8* %122, i8** @.tvm_func.vm.builtin.match_shape, align 8, !dbg !368
  br label %handle_init_end34, !dbg !368

call_end38:                                       ; preds = %handle_init_end34
  %123 = bitcast i8* %stack_value to i8**, !dbg !368
  store i8* %ctx_ptr, i8** %123, align 8, !dbg !368
  %124 = icmp eq i8* %ctx_ptr, null, !dbg !368
  %. = select i1 %124, i32 4, i32 3, !dbg !368
  store i32 %., i32* %stack_tcode, align 4, !dbg !368, !tbaa !388
  %125 = call i32 @TVMBackendAnyListSetPackedArg(i8* %c, i32 6, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 1), !dbg !368
  store i64 0, i64* %68, align 8, !dbg !368
  store i32 0, i32* %69, align 4, !dbg !368, !tbaa !390
  %126 = call i32 @TVMBackendAnyListSetPackedArg(i8* %c, i32 7, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 3), !dbg !368
  %127 = call i32 @TVMBackendAnyListSetPackedArg(i8* %c, i32 8, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 4), !dbg !368
  %128 = bitcast i8* %73 to %0*, !dbg !368
  %129 = load i32 (i8*, %0*, i32*, i32, %0*, i32*)*, i32 (i8*, %0*, i32*, i32, %0*, i32*)** @__TVMFuncCall, align 8, !dbg !368, !tbaa !22
  %130 = load i8*, i8** @.tvm_func.vm.builtin.alloc_storage, align 8, !dbg !368
  %.not187 = icmp eq i8* %130, null, !dbg !368
  br i1 %.not187, label %handle_init42, label %handle_init_end43, !dbg !368, !prof !25

handle_init42:                                    ; preds = %call_end38
  %131 = load i8*, i8** @__tvm_module_ctx, align 8, !dbg !368, !tbaa !22
  %132 = load i32 (i8*, i8*, i8**)*, i32 (i8*, i8*, i8**)** @__TVMBackendGetFuncFromEnv, align 8, !dbg !368, !tbaa !22
  %133 = call i32 %132(i8* %131, i8* getelementptr inbounds ([25 x i8], [25 x i8]* @.str.9, i64 0, i64 0), i8** nonnull %11), !dbg !368
  %134 = icmp eq i32 %133, 0, !dbg !368
  br i1 %134, label %call_end45, label %common.ret, !dbg !368, !prof !21

handle_init_end43:                                ; preds = %call_end45, %call_end38
  %135 = phi i8* [ %130, %call_end38 ], [ %138, %call_end45 ], !dbg !368
  %136 = call i32 %129(i8* %135, %0* nonnull %24, i32* nonnull %stack_tcode, i32 5, %0* nonnull %128, i32* nonnull %75), !dbg !368
  %137 = icmp eq i32 %136, 0, !dbg !368
  br i1 %137, label %call_end47, label %common.ret, !dbg !368, !prof !21

call_end45:                                       ; preds = %handle_init42
  %138 = load i8*, i8** %11, align 8, !dbg !368
  store i8* %138, i8** @.tvm_func.vm.builtin.alloc_storage, align 8, !dbg !368
  br label %handle_init_end43, !dbg !368

call_end47:                                       ; preds = %handle_init_end43
  %139 = call i32 @TVMBackendAnyListMoveFromPackedReturn(i8* %r, i32 4, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 5), !dbg !368
  %140 = call i32 @TVMBackendAnyListSetPackedArg(i8* %r, i32 4, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 0), !dbg !368
  store i64 0, i64* %20, align 8, !dbg !368
  store i32 0, i32* %21, align 4, !dbg !368, !tbaa !369
  %141 = call i32 @TVMBackendAnyListSetPackedArg(i8* %c, i32 9, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 2), !dbg !368
  %142 = call i32 @TVMBackendAnyListSetPackedArg(i8* %c, i32 10, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 3), !dbg !368
  %143 = load i32 (i8*, %0*, i32*, i32, %0*, i32*)*, i32 (i8*, %0*, i32*, i32, %0*, i32*)** @__TVMFuncCall, align 8, !dbg !368, !tbaa !22
  %144 = load i8*, i8** @.tvm_func.vm.builtin.alloc_tensor, align 8, !dbg !368
  %.not188 = icmp eq i8* %144, null, !dbg !368
  br i1 %.not188, label %handle_init48, label %handle_init_end49, !dbg !368, !prof !25

handle_init48:                                    ; preds = %call_end47
  %145 = load i8*, i8** @__tvm_module_ctx, align 8, !dbg !368, !tbaa !22
  %146 = load i32 (i8*, i8*, i8**)*, i32 (i8*, i8*, i8**)** @__TVMBackendGetFuncFromEnv, align 8, !dbg !368, !tbaa !22
  %147 = call i32 %146(i8* %145, i8* getelementptr inbounds ([24 x i8], [24 x i8]* @.str.10, i64 0, i64 0), i8** nonnull %10), !dbg !368
  %148 = icmp eq i32 %147, 0, !dbg !368
  br i1 %148, label %call_end51, label %common.ret, !dbg !368, !prof !21

handle_init_end49:                                ; preds = %call_end51, %call_end47
  %149 = phi i8* [ %144, %call_end47 ], [ %152, %call_end51 ], !dbg !368
  %150 = call i32 %143(i8* %149, %0* nonnull %24, i32* nonnull %stack_tcode, i32 4, %0* nonnull %26, i32* nonnull %27), !dbg !368
  %151 = icmp eq i32 %150, 0, !dbg !368
  br i1 %151, label %call_end53, label %common.ret, !dbg !368, !prof !21

call_end51:                                       ; preds = %handle_init48
  %152 = load i8*, i8** %10, align 8, !dbg !368
  store i8* %152, i8** @.tvm_func.vm.builtin.alloc_tensor, align 8, !dbg !368
  br label %handle_init_end49, !dbg !368

call_end53:                                       ; preds = %handle_init_end49
  %153 = call i32 @TVMBackendAnyListMoveFromPackedReturn(i8* %r, i32 5, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 4), !dbg !368
  %154 = load i32 (i8*, %0*, i32*, i32, %0*, i32*)*, i32 (i8*, %0*, i32*, i32, %0*, i32*)** @__TVMFuncCall, align 8, !dbg !368, !tbaa !22
  %155 = load i8*, i8** @.tvm_func.vm.builtin.null_value, align 8, !dbg !368
  %.not189 = icmp eq i8* %155, null, !dbg !368
  br i1 %.not189, label %handle_init54, label %handle_init_end55, !dbg !368, !prof !25

handle_init54:                                    ; preds = %call_end53
  %156 = load i8*, i8** @__tvm_module_ctx, align 8, !dbg !368, !tbaa !22
  %157 = load i32 (i8*, i8*, i8**)*, i32 (i8*, i8*, i8**)** @__TVMBackendGetFuncFromEnv, align 8, !dbg !368, !tbaa !22
  %158 = call i32 %157(i8* %156, i8* getelementptr inbounds ([22 x i8], [22 x i8]* @.str.11, i64 0, i64 0), i8** nonnull %9), !dbg !368
  %159 = icmp eq i32 %158, 0, !dbg !368
  br i1 %159, label %call_end57, label %common.ret, !dbg !368, !prof !21

handle_init_end55:                                ; preds = %call_end57, %call_end53
  %160 = phi i8* [ %155, %call_end53 ], [ %163, %call_end57 ], !dbg !368
  %161 = call i32 %154(i8* %160, %0* nonnull %24, i32* nonnull %stack_tcode, i32 0, %0* nonnull %24, i32* nonnull %stack_tcode), !dbg !368
  %162 = icmp eq i32 %161, 0, !dbg !368
  br i1 %162, label %call_end59, label %common.ret, !dbg !368, !prof !21

call_end57:                                       ; preds = %handle_init54
  %163 = load i8*, i8** %9, align 8, !dbg !368
  store i8* %163, i8** @.tvm_func.vm.builtin.null_value, align 8, !dbg !368
  br label %handle_init_end55, !dbg !368

call_end59:                                       ; preds = %handle_init_end55
  %164 = call i32 @TVMBackendAnyListMoveFromPackedReturn(i8* %r, i32 4, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 0), !dbg !368
  %165 = call i32 @TVMBackendAnyListSetPackedArg(i8* %r, i32 0, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 0), !dbg !368
  %166 = call i32 @TVMBackendAnyListSetPackedArg(i8* %r, i32 1, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 1), !dbg !368
  %167 = call i32 @TVMBackendAnyListSetPackedArg(i8* %r, i32 5, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 2), !dbg !368
  %168 = call i32 @matmul(i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 3, i8* undef, i32* undef, i8* undef), !dbg !368
  %169 = icmp eq i32 %168, 0, !dbg !368
  br i1 %169, label %call_end61, label %common.ret, !dbg !368, !prof !21

call_end61:                                       ; preds = %call_end59
  store i8* %ctx_ptr, i8** %123, align 8, !dbg !368
  store i32 %., i32* %stack_tcode, align 4, !dbg !368, !tbaa !388
  %170 = call i32 @TVMBackendAnyListSetPackedArg(i8* %c, i32 6, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 1), !dbg !368
  store i64 0, i64* %68, align 8, !dbg !368
  store i32 0, i32* %69, align 4, !dbg !368, !tbaa !390
  %171 = call i32 @TVMBackendAnyListSetPackedArg(i8* %c, i32 11, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 3), !dbg !368
  %172 = call i32 @TVMBackendAnyListSetPackedArg(i8* %c, i32 8, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 4), !dbg !368
  %173 = load i32 (i8*, %0*, i32*, i32, %0*, i32*)*, i32 (i8*, %0*, i32*, i32, %0*, i32*)** @__TVMFuncCall, align 8, !dbg !368, !tbaa !22
  %174 = load i8*, i8** @.tvm_func.vm.builtin.alloc_storage, align 8, !dbg !368
  %.not191 = icmp eq i8* %174, null, !dbg !368
  br i1 %.not191, label %handle_init65, label %handle_init_end66, !dbg !368, !prof !25

handle_init65:                                    ; preds = %call_end61
  %175 = load i8*, i8** @__tvm_module_ctx, align 8, !dbg !368, !tbaa !22
  %176 = load i32 (i8*, i8*, i8**)*, i32 (i8*, i8*, i8**)** @__TVMBackendGetFuncFromEnv, align 8, !dbg !368, !tbaa !22
  %177 = call i32 %176(i8* %175, i8* getelementptr inbounds ([25 x i8], [25 x i8]* @.str.9, i64 0, i64 0), i8** nonnull %8), !dbg !368
  %178 = icmp eq i32 %177, 0, !dbg !368
  br i1 %178, label %call_end68, label %common.ret, !dbg !368, !prof !21

handle_init_end66:                                ; preds = %call_end68, %call_end61
  %179 = phi i8* [ %174, %call_end61 ], [ %182, %call_end68 ], !dbg !368
  %180 = call i32 %173(i8* %179, %0* nonnull %24, i32* nonnull %stack_tcode, i32 5, %0* nonnull %128, i32* nonnull %75), !dbg !368
  %181 = icmp eq i32 %180, 0, !dbg !368
  br i1 %181, label %call_end70, label %common.ret, !dbg !368, !prof !21

call_end68:                                       ; preds = %handle_init65
  %182 = load i8*, i8** %8, align 8, !dbg !368
  store i8* %182, i8** @.tvm_func.vm.builtin.alloc_storage, align 8, !dbg !368
  br label %handle_init_end66, !dbg !368

call_end70:                                       ; preds = %handle_init_end66
  %183 = call i32 @TVMBackendAnyListMoveFromPackedReturn(i8* %r, i32 6, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 5), !dbg !368
  %184 = call i32 @TVMBackendAnyListSetPackedArg(i8* %r, i32 6, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 0), !dbg !368
  store i64 0, i64* %20, align 8, !dbg !368
  store i32 0, i32* %21, align 4, !dbg !368, !tbaa !369
  %185 = call i32 @TVMBackendAnyListSetPackedArg(i8* %c, i32 9, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 2), !dbg !368
  %186 = call i32 @TVMBackendAnyListSetPackedArg(i8* %c, i32 12, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 3), !dbg !368
  %187 = load i32 (i8*, %0*, i32*, i32, %0*, i32*)*, i32 (i8*, %0*, i32*, i32, %0*, i32*)** @__TVMFuncCall, align 8, !dbg !368, !tbaa !22
  %188 = load i8*, i8** @.tvm_func.vm.builtin.alloc_tensor, align 8, !dbg !368
  %.not192 = icmp eq i8* %188, null, !dbg !368
  br i1 %.not192, label %handle_init71, label %handle_init_end72, !dbg !368, !prof !25

handle_init71:                                    ; preds = %call_end70
  %189 = load i8*, i8** @__tvm_module_ctx, align 8, !dbg !368, !tbaa !22
  %190 = load i32 (i8*, i8*, i8**)*, i32 (i8*, i8*, i8**)** @__TVMBackendGetFuncFromEnv, align 8, !dbg !368, !tbaa !22
  %191 = call i32 %190(i8* %189, i8* getelementptr inbounds ([24 x i8], [24 x i8]* @.str.10, i64 0, i64 0), i8** nonnull %7), !dbg !368
  %192 = icmp eq i32 %191, 0, !dbg !368
  br i1 %192, label %call_end74, label %common.ret, !dbg !368, !prof !21

handle_init_end72:                                ; preds = %call_end74, %call_end70
  %193 = phi i8* [ %188, %call_end70 ], [ %196, %call_end74 ], !dbg !368
  %194 = call i32 %187(i8* %193, %0* nonnull %24, i32* nonnull %stack_tcode, i32 4, %0* nonnull %26, i32* nonnull %27), !dbg !368
  %195 = icmp eq i32 %194, 0, !dbg !368
  br i1 %195, label %call_end76, label %common.ret, !dbg !368, !prof !21

call_end74:                                       ; preds = %handle_init71
  %196 = load i8*, i8** %7, align 8, !dbg !368
  store i8* %196, i8** @.tvm_func.vm.builtin.alloc_tensor, align 8, !dbg !368
  br label %handle_init_end72, !dbg !368

call_end76:                                       ; preds = %handle_init_end72
  %197 = call i32 @TVMBackendAnyListMoveFromPackedReturn(i8* %r, i32 7, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 4), !dbg !368
  %198 = load i32 (i8*, %0*, i32*, i32, %0*, i32*)*, i32 (i8*, %0*, i32*, i32, %0*, i32*)** @__TVMFuncCall, align 8, !dbg !368, !tbaa !22
  %199 = load i8*, i8** @.tvm_func.vm.builtin.null_value, align 8, !dbg !368
  %.not193 = icmp eq i8* %199, null, !dbg !368
  br i1 %.not193, label %handle_init77, label %handle_init_end78, !dbg !368, !prof !25

handle_init77:                                    ; preds = %call_end76
  %200 = load i8*, i8** @__tvm_module_ctx, align 8, !dbg !368, !tbaa !22
  %201 = load i32 (i8*, i8*, i8**)*, i32 (i8*, i8*, i8**)** @__TVMBackendGetFuncFromEnv, align 8, !dbg !368, !tbaa !22
  %202 = call i32 %201(i8* %200, i8* getelementptr inbounds ([22 x i8], [22 x i8]* @.str.11, i64 0, i64 0), i8** nonnull %6), !dbg !368
  %203 = icmp eq i32 %202, 0, !dbg !368
  br i1 %203, label %call_end80, label %common.ret, !dbg !368, !prof !21

handle_init_end78:                                ; preds = %call_end80, %call_end76
  %204 = phi i8* [ %199, %call_end76 ], [ %207, %call_end80 ], !dbg !368
  %205 = call i32 %198(i8* %204, %0* nonnull %24, i32* nonnull %stack_tcode, i32 0, %0* nonnull %24, i32* nonnull %stack_tcode), !dbg !368
  %206 = icmp eq i32 %205, 0, !dbg !368
  br i1 %206, label %call_end82, label %common.ret, !dbg !368, !prof !21

call_end80:                                       ; preds = %handle_init77
  %207 = load i8*, i8** %6, align 8, !dbg !368
  store i8* %207, i8** @.tvm_func.vm.builtin.null_value, align 8, !dbg !368
  br label %handle_init_end78, !dbg !368

call_end82:                                       ; preds = %handle_init_end78
  %208 = call i32 @TVMBackendAnyListMoveFromPackedReturn(i8* %r, i32 6, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 0), !dbg !368
  %209 = call i32 @TVMBackendAnyListSetPackedArg(i8* %r, i32 5, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 0), !dbg !368
  %210 = call i32 @TVMBackendAnyListSetPackedArg(i8* %r, i32 2, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 1), !dbg !368
  %211 = call i32 @TVMBackendAnyListSetPackedArg(i8* %r, i32 7, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 2), !dbg !368
  %212 = call i32 @add(i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 3, i8* undef, i32* undef, i8* undef), !dbg !368
  %213 = icmp eq i32 %212, 0, !dbg !368
  br i1 %213, label %call_end84, label %common.ret, !dbg !368, !prof !21

call_end84:                                       ; preds = %call_end82
  store i8* %ctx_ptr, i8** %123, align 8, !dbg !368
  store i32 %., i32* %stack_tcode, align 4, !dbg !368, !tbaa !388
  %214 = call i32 @TVMBackendAnyListSetPackedArg(i8* %c, i32 6, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 1), !dbg !368
  store i64 0, i64* %68, align 8, !dbg !368
  store i32 0, i32* %69, align 4, !dbg !368, !tbaa !390
  %215 = call i32 @TVMBackendAnyListSetPackedArg(i8* %c, i32 13, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 3), !dbg !368
  %216 = call i32 @TVMBackendAnyListSetPackedArg(i8* %c, i32 8, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 4), !dbg !368
  %217 = load i32 (i8*, %0*, i32*, i32, %0*, i32*)*, i32 (i8*, %0*, i32*, i32, %0*, i32*)** @__TVMFuncCall, align 8, !dbg !368, !tbaa !22
  %218 = load i8*, i8** @.tvm_func.vm.builtin.alloc_storage, align 8, !dbg !368
  %.not195 = icmp eq i8* %218, null, !dbg !368
  br i1 %.not195, label %handle_init88, label %handle_init_end89, !dbg !368, !prof !25

handle_init88:                                    ; preds = %call_end84
  %219 = load i8*, i8** @__tvm_module_ctx, align 8, !dbg !368, !tbaa !22
  %220 = load i32 (i8*, i8*, i8**)*, i32 (i8*, i8*, i8**)** @__TVMBackendGetFuncFromEnv, align 8, !dbg !368, !tbaa !22
  %221 = call i32 %220(i8* %219, i8* getelementptr inbounds ([25 x i8], [25 x i8]* @.str.9, i64 0, i64 0), i8** nonnull %5), !dbg !368
  %222 = icmp eq i32 %221, 0, !dbg !368
  br i1 %222, label %call_end91, label %common.ret, !dbg !368, !prof !21

handle_init_end89:                                ; preds = %call_end91, %call_end84
  %223 = phi i8* [ %218, %call_end84 ], [ %226, %call_end91 ], !dbg !368
  %224 = call i32 %217(i8* %223, %0* nonnull %24, i32* nonnull %stack_tcode, i32 5, %0* nonnull %128, i32* nonnull %75), !dbg !368
  %225 = icmp eq i32 %224, 0, !dbg !368
  br i1 %225, label %call_end93, label %common.ret, !dbg !368, !prof !21

call_end91:                                       ; preds = %handle_init88
  %226 = load i8*, i8** %5, align 8, !dbg !368
  store i8* %226, i8** @.tvm_func.vm.builtin.alloc_storage, align 8, !dbg !368
  br label %handle_init_end89, !dbg !368

call_end93:                                       ; preds = %handle_init_end89
  %227 = call i32 @TVMBackendAnyListMoveFromPackedReturn(i8* %r, i32 8, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 5), !dbg !368
  %228 = call i32 @TVMBackendAnyListSetPackedArg(i8* %r, i32 8, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 0), !dbg !368
  store i64 0, i64* %20, align 8, !dbg !368
  store i32 0, i32* %21, align 4, !dbg !368, !tbaa !369
  %229 = call i32 @TVMBackendAnyListSetPackedArg(i8* %c, i32 9, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 2), !dbg !368
  %230 = call i32 @TVMBackendAnyListSetPackedArg(i8* %c, i32 14, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 3), !dbg !368
  %231 = load i32 (i8*, %0*, i32*, i32, %0*, i32*)*, i32 (i8*, %0*, i32*, i32, %0*, i32*)** @__TVMFuncCall, align 8, !dbg !368, !tbaa !22
  %232 = load i8*, i8** @.tvm_func.vm.builtin.alloc_tensor, align 8, !dbg !368
  %.not196 = icmp eq i8* %232, null, !dbg !368
  br i1 %.not196, label %handle_init94, label %handle_init_end95, !dbg !368, !prof !25

handle_init94:                                    ; preds = %call_end93
  %233 = load i8*, i8** @__tvm_module_ctx, align 8, !dbg !368, !tbaa !22
  %234 = load i32 (i8*, i8*, i8**)*, i32 (i8*, i8*, i8**)** @__TVMBackendGetFuncFromEnv, align 8, !dbg !368, !tbaa !22
  %235 = call i32 %234(i8* %233, i8* getelementptr inbounds ([24 x i8], [24 x i8]* @.str.10, i64 0, i64 0), i8** nonnull %4), !dbg !368
  %236 = icmp eq i32 %235, 0, !dbg !368
  br i1 %236, label %call_end97, label %common.ret, !dbg !368, !prof !21

handle_init_end95:                                ; preds = %call_end97, %call_end93
  %237 = phi i8* [ %232, %call_end93 ], [ %240, %call_end97 ], !dbg !368
  %238 = call i32 %231(i8* %237, %0* nonnull %24, i32* nonnull %stack_tcode, i32 4, %0* nonnull %26, i32* nonnull %27), !dbg !368
  %239 = icmp eq i32 %238, 0, !dbg !368
  br i1 %239, label %call_end99, label %common.ret, !dbg !368, !prof !21

call_end97:                                       ; preds = %handle_init94
  %240 = load i8*, i8** %4, align 8, !dbg !368
  store i8* %240, i8** @.tvm_func.vm.builtin.alloc_tensor, align 8, !dbg !368
  br label %handle_init_end95, !dbg !368

call_end99:                                       ; preds = %handle_init_end95
  %241 = call i32 @TVMBackendAnyListMoveFromPackedReturn(i8* %r, i32 9, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 4), !dbg !368
  %242 = load i32 (i8*, %0*, i32*, i32, %0*, i32*)*, i32 (i8*, %0*, i32*, i32, %0*, i32*)** @__TVMFuncCall, align 8, !dbg !368, !tbaa !22
  %243 = load i8*, i8** @.tvm_func.vm.builtin.null_value, align 8, !dbg !368
  %.not197 = icmp eq i8* %243, null, !dbg !368
  br i1 %.not197, label %handle_init100, label %handle_init_end101, !dbg !368, !prof !25

handle_init100:                                   ; preds = %call_end99
  %244 = load i8*, i8** @__tvm_module_ctx, align 8, !dbg !368, !tbaa !22
  %245 = load i32 (i8*, i8*, i8**)*, i32 (i8*, i8*, i8**)** @__TVMBackendGetFuncFromEnv, align 8, !dbg !368, !tbaa !22
  %246 = call i32 %245(i8* %244, i8* getelementptr inbounds ([22 x i8], [22 x i8]* @.str.11, i64 0, i64 0), i8** nonnull %3), !dbg !368
  %247 = icmp eq i32 %246, 0, !dbg !368
  br i1 %247, label %call_end103, label %common.ret, !dbg !368, !prof !21

handle_init_end101:                               ; preds = %call_end103, %call_end99
  %248 = phi i8* [ %243, %call_end99 ], [ %251, %call_end103 ], !dbg !368
  %249 = call i32 %242(i8* %248, %0* nonnull %24, i32* nonnull %stack_tcode, i32 0, %0* nonnull %24, i32* nonnull %stack_tcode), !dbg !368
  %250 = icmp eq i32 %249, 0, !dbg !368
  br i1 %250, label %call_end105, label %common.ret, !dbg !368, !prof !21

call_end103:                                      ; preds = %handle_init100
  %251 = load i8*, i8** %3, align 8, !dbg !368
  store i8* %251, i8** @.tvm_func.vm.builtin.null_value, align 8, !dbg !368
  br label %handle_init_end101, !dbg !368

call_end105:                                      ; preds = %handle_init_end101
  %252 = call i32 @TVMBackendAnyListMoveFromPackedReturn(i8* %r, i32 8, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 0), !dbg !368
  %253 = call i32 @TVMBackendAnyListSetPackedArg(i8* %r, i32 7, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 0), !dbg !368
  %254 = call i32 @TVMBackendAnyListSetPackedArg(i8* %r, i32 9, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 1), !dbg !368
  %255 = bitcast i8* %67 to %0*, !dbg !368
  %256 = call i32 @relu(i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 2, i8* undef, i32* undef, i8* undef), !dbg !368
  %257 = icmp eq i32 %256, 0, !dbg !368
  br i1 %257, label %call_end107, label %common.ret, !dbg !368, !prof !21

call_end107:                                      ; preds = %call_end105
  %258 = load i32 (i8*, %0*, i32*, i32, %0*, i32*)*, i32 (i8*, %0*, i32*, i32, %0*, i32*)** @__TVMFuncCall, align 8, !dbg !368, !tbaa !22
  %259 = load i8*, i8** @.tvm_func.vm.builtin.null_value, align 8, !dbg !368
  %.not198 = icmp eq i8* %259, null, !dbg !368
  br i1 %.not198, label %handle_init108, label %handle_init_end109, !dbg !368, !prof !25

handle_init108:                                   ; preds = %call_end107
  %260 = load i8*, i8** @__tvm_module_ctx, align 8, !dbg !368, !tbaa !22
  %261 = load i32 (i8*, i8*, i8**)*, i32 (i8*, i8*, i8**)** @__TVMBackendGetFuncFromEnv, align 8, !dbg !368, !tbaa !22
  %262 = call i32 %261(i8* %260, i8* getelementptr inbounds ([22 x i8], [22 x i8]* @.str.11, i64 0, i64 0), i8** nonnull %2), !dbg !368
  %263 = icmp eq i32 %262, 0, !dbg !368
  br i1 %263, label %call_end111, label %common.ret, !dbg !368, !prof !21

handle_init_end109:                               ; preds = %call_end111, %call_end107
  %264 = phi i8* [ %259, %call_end107 ], [ %267, %call_end111 ], !dbg !368
  %265 = call i32 %258(i8* %264, %0* nonnull %24, i32* nonnull %stack_tcode, i32 0, %0* nonnull %24, i32* nonnull %stack_tcode), !dbg !368
  %266 = icmp eq i32 %265, 0, !dbg !368
  br i1 %266, label %call_end113, label %common.ret, !dbg !368, !prof !21

call_end111:                                      ; preds = %handle_init108
  %267 = load i8*, i8** %2, align 8, !dbg !368
  store i8* %267, i8** @.tvm_func.vm.builtin.null_value, align 8, !dbg !368
  br label %handle_init_end109, !dbg !368

call_end113:                                      ; preds = %handle_init_end109
  %268 = call i32 @TVMBackendAnyListMoveFromPackedReturn(i8* %r, i32 7, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 0), !dbg !368
  %269 = call i32 @TVMBackendAnyListSetPackedArg(i8* %r, i32 5, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 0), !dbg !368
  %270 = call i32 @TVMBackendAnyListSetPackedArg(i8* %r, i32 9, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 1), !dbg !368
  %271 = load i32 (i8*, %0*, i32*, i32, %0*, i32*)*, i32 (i8*, %0*, i32*, i32, %0*, i32*)** @__TVMFuncCall, align 8, !dbg !368, !tbaa !22
  %272 = load i8*, i8** @.tvm_func.vm.builtin.make_tuple, align 8, !dbg !368
  %.not199 = icmp eq i8* %272, null, !dbg !368
  br i1 %.not199, label %handle_init114, label %handle_init_end115, !dbg !368, !prof !25

handle_init114:                                   ; preds = %call_end113
  %273 = load i8*, i8** @__tvm_module_ctx, align 8, !dbg !368, !tbaa !22
  %274 = load i32 (i8*, i8*, i8**)*, i32 (i8*, i8*, i8**)** @__TVMBackendGetFuncFromEnv, align 8, !dbg !368, !tbaa !22
  %275 = call i32 %274(i8* %273, i8* getelementptr inbounds ([22 x i8], [22 x i8]* @.str.12, i64 0, i64 0), i8** nonnull %1), !dbg !368
  %276 = icmp eq i32 %275, 0, !dbg !368
  br i1 %276, label %call_end117, label %common.ret, !dbg !368, !prof !21

handle_init_end115:                               ; preds = %call_end117, %call_end113
  %277 = phi i8* [ %272, %call_end113 ], [ %280, %call_end117 ], !dbg !368
  %278 = call i32 %271(i8* %277, %0* nonnull %24, i32* nonnull %stack_tcode, i32 2, %0* nonnull %255, i32* nonnull %69), !dbg !368
  %279 = icmp eq i32 %278, 0, !dbg !368
  br i1 %279, label %call_end119, label %common.ret, !dbg !368, !prof !21

call_end117:                                      ; preds = %handle_init114
  %280 = load i8*, i8** %1, align 8, !dbg !368
  store i8* %280, i8** @.tvm_func.vm.builtin.make_tuple, align 8, !dbg !368
  br label %handle_init_end115, !dbg !368

call_end119:                                      ; preds = %handle_init_end115
  %281 = call i32 @TVMBackendAnyListMoveFromPackedReturn(i8* %r, i32 10, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 2), !dbg !368
  %282 = call i32 @TVMBackendAnyListSetPackedArg(i8* %r, i32 10, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 0), !dbg !368
  %283 = load i32 (i8*, %0*, i32*, i32, %0*, i32*)*, i32 (i8*, %0*, i32*, i32, %0*, i32*)** @__TVMFuncCall, align 8, !dbg !368, !tbaa !22
  %284 = load i8*, i8** @.tvm_func.vm.builtin.copy, align 8, !dbg !368
  %.not200 = icmp eq i8* %284, null, !dbg !368
  br i1 %.not200, label %handle_init120, label %handle_init_end121, !dbg !368, !prof !25

handle_init120:                                   ; preds = %call_end119
  %285 = load i8*, i8** @__tvm_module_ctx, align 8, !dbg !368, !tbaa !22
  %286 = load i32 (i8*, i8*, i8**)*, i32 (i8*, i8*, i8**)** @__TVMBackendGetFuncFromEnv, align 8, !dbg !368, !tbaa !22
  %287 = call i32 %286(i8* %285, i8* getelementptr inbounds ([16 x i8], [16 x i8]* @.str.13, i64 0, i64 0), i8** nonnull %0), !dbg !368
  %288 = icmp eq i32 %287, 0, !dbg !368
  br i1 %288, label %call_end123, label %common.ret, !dbg !368, !prof !21

handle_init_end121:                               ; preds = %call_end123, %call_end119
  %289 = phi i8* [ %284, %call_end119 ], [ %292, %call_end123 ], !dbg !368
  %290 = call i32 %283(i8* %289, %0* nonnull %24, i32* nonnull %stack_tcode, i32 1, %0* nonnull %65, i32* nonnull %21), !dbg !368
  %291 = icmp eq i32 %290, 0, !dbg !368
  br i1 %291, label %call_end125, label %common.ret, !dbg !368, !prof !21

call_end123:                                      ; preds = %handle_init120
  %292 = load i8*, i8** %0, align 8, !dbg !368
  store i8* %292, i8** @.tvm_func.vm.builtin.copy, align 8, !dbg !368
  br label %handle_init_end121, !dbg !368

call_end125:                                      ; preds = %handle_init_end121
  %293 = call i32 @TVMBackendAnyListMoveFromPackedReturn(i8* %r, i32 3, i8* nonnull %stack_value, i32* nonnull %stack_tcode, i32 1), !dbg !368
  br label %common.ret
}

declare i32 @TVMBackendAnyListSetPackedArg(i8*, i32, i8*, i32*, i32) local_unnamed_addr

declare i32 @TVMBackendAnyListMoveFromPackedReturn(i8*, i32, i8*, i32*, i32) local_unnamed_addr

; Function Attrs: inaccessiblememonly mustprogress nofree nosync nounwind willreturn
declare void @llvm.assume(i1 noundef) #3

; Function Attrs: nofree noinline norecurse nosync nounwind
define internal fastcc void @add_compute_(float* noalias nocapture writeonly align 64 %T_add, float* noalias nocapture readonly align 64 %c, float* noalias nocapture readonly align 64 %b) unnamed_addr #4 !dbg !393 {
entry:
  call void @llvm.dbg.value(metadata float* %T_add, metadata !397, metadata !DIExpression()), !dbg !400
  call void @llvm.dbg.value(metadata float* %c, metadata !398, metadata !DIExpression()), !dbg !400
  call void @llvm.dbg.value(metadata float* %b, metadata !399, metadata !DIExpression()), !dbg !400
  call void @llvm.dbg.declare(metadata i32 0, metadata !401, metadata !DIExpression()), !dbg !400
  call void @llvm.dbg.declare(metadata i64 0, metadata !401, metadata !DIExpression()), !dbg !400
  call void @llvm.dbg.declare(metadata i32 0, metadata !402, metadata !DIExpression()), !dbg !400
  call void @llvm.dbg.declare(metadata i64 0, metadata !402, metadata !DIExpression()), !dbg !400
  call void @llvm.dbg.declare(metadata i64 0, metadata !403, metadata !DIExpression()), !dbg !400
  call void @llvm.dbg.declare(metadata i64 0, metadata !403, metadata !DIExpression()), !dbg !400
  call void @llvm.dbg.declare(metadata i64 1, metadata !402, metadata !DIExpression()), !dbg !400
  call void @llvm.dbg.declare(metadata i64 1, metadata !402, metadata !DIExpression()), !dbg !400
  call void @llvm.dbg.declare(metadata i64 1, metadata !403, metadata !DIExpression()), !dbg !400
  call void @llvm.dbg.declare(metadata i64 1, metadata !403, metadata !DIExpression()), !dbg !400
  %0 = bitcast float* %b to <2 x float>*, !dbg !400
  %1 = load <2 x float>, <2 x float>* %0, align 64, !dbg !400, !tbaa !404
  %shuffle = shufflevector <2 x float> %1, <2 x float> poison, <4 x i32> <i32 0, i32 1, i32 0, i32 1>, !dbg !400
  call void @llvm.dbg.declare(metadata i64 2, metadata !402, metadata !DIExpression()), !dbg !400
  call void @llvm.dbg.declare(metadata i64 1, metadata !401, metadata !DIExpression()), !dbg !400
  call void @llvm.dbg.declare(metadata i64 1, metadata !401, metadata !DIExpression()), !dbg !400
  call void @llvm.dbg.declare(metadata i32 0, metadata !402, metadata !DIExpression()), !dbg !400
  call void @llvm.dbg.declare(metadata i64 0, metadata !402, metadata !DIExpression()), !dbg !400
  call void @llvm.dbg.declare(metadata i64 2, metadata !403, metadata !DIExpression()), !dbg !400
  call void @llvm.dbg.declare(metadata i64 2, metadata !403, metadata !DIExpression()), !dbg !400
  call void @llvm.dbg.declare(metadata i64 1, metadata !402, metadata !DIExpression()), !dbg !400
  call void @llvm.dbg.declare(metadata i64 1, metadata !402, metadata !DIExpression()), !dbg !400
  call void @llvm.dbg.declare(metadata i64 3, metadata !403, metadata !DIExpression()), !dbg !400
  call void @llvm.dbg.declare(metadata i64 3, metadata !403, metadata !DIExpression()), !dbg !400
  %2 = bitcast float* %c to <4 x float>*, !dbg !400
  %3 = load <4 x float>, <4 x float>* %2, align 64, !dbg !400, !tbaa !406
  %4 = fadd <4 x float> %shuffle, %3, !dbg !400
  %5 = bitcast float* %T_add to <4 x float>*, !dbg !400
  store <4 x float> %4, <4 x float>* %5, align 64, !dbg !400, !tbaa !408
  call void @llvm.dbg.declare(metadata i64 2, metadata !402, metadata !DIExpression()), !dbg !400
  call void @llvm.dbg.declare(metadata i64 2, metadata !401, metadata !DIExpression()), !dbg !400
  ret void, !dbg !400
}

; Function Attrs: nofree noinline nosync nounwind
define internal fastcc void @matmul_compute_(float* noalias nocapture align 64 %matmul, float* noalias nocapture readonly align 64 %x, float* noalias nocapture readonly align 64 %w) unnamed_addr #5 !dbg !410 {
entry:
  call void @llvm.dbg.value(metadata float* %matmul, metadata !412, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.value(metadata float* %x, metadata !413, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.value(metadata float* %w, metadata !414, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i32 0, metadata !416, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 0, metadata !416, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i32 0, metadata !417, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 0, metadata !417, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i32 0, metadata !418, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 0, metadata !418, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 0, metadata !419, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 0, metadata !419, metadata !DIExpression()), !dbg !415
  %0 = load float, float* %x, align 64, !dbg !415, !tbaa !420
  call void @llvm.dbg.declare(metadata i64 1, metadata !418, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 1, metadata !418, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 0, metadata !419, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 0, metadata !419, metadata !DIExpression()), !dbg !415
  %1 = getelementptr inbounds float, float* %x, i64 1, !dbg !415
  %2 = load float, float* %1, align 4, !dbg !415, !tbaa !420
  %3 = getelementptr inbounds float, float* %w, i64 2, !dbg !415
  call void @llvm.dbg.declare(metadata i64 2, metadata !418, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 2, metadata !418, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 0, metadata !419, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 0, metadata !419, metadata !DIExpression()), !dbg !415
  %4 = getelementptr inbounds float, float* %x, i64 2, !dbg !415
  %5 = load float, float* %4, align 8, !dbg !415, !tbaa !420
  %6 = getelementptr inbounds float, float* %w, i64 4, !dbg !415
  call void @llvm.dbg.declare(metadata i64 3, metadata !418, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 1, metadata !417, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 1, metadata !417, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i32 0, metadata !418, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 0, metadata !418, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 1, metadata !419, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 1, metadata !419, metadata !DIExpression()), !dbg !415
  %7 = bitcast float* %w to <2 x float>*, !dbg !415
  %8 = load <2 x float>, <2 x float>* %7, align 64, !dbg !415, !tbaa !422
  %shuffle13 = shufflevector <2 x float> %8, <2 x float> poison, <4 x i32> <i32 0, i32 1, i32 0, i32 1>, !dbg !415
  call void @llvm.dbg.declare(metadata i64 1, metadata !418, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 1, metadata !418, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 1, metadata !419, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 1, metadata !419, metadata !DIExpression()), !dbg !415
  %9 = bitcast float* %3 to <2 x float>*, !dbg !415
  %10 = load <2 x float>, <2 x float>* %9, align 8, !dbg !415, !tbaa !422
  %shuffle11 = shufflevector <2 x float> %10, <2 x float> poison, <4 x i32> <i32 0, i32 1, i32 0, i32 1>, !dbg !415
  call void @llvm.dbg.declare(metadata i64 2, metadata !418, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 2, metadata !418, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 1, metadata !419, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 1, metadata !419, metadata !DIExpression()), !dbg !415
  %11 = bitcast float* %6 to <2 x float>*, !dbg !415
  %12 = load <2 x float>, <2 x float>* %11, align 16, !dbg !415, !tbaa !422
  %shuffle9 = shufflevector <2 x float> %12, <2 x float> poison, <4 x i32> <i32 0, i32 1, i32 0, i32 1>, !dbg !415
  call void @llvm.dbg.declare(metadata i64 3, metadata !418, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 2, metadata !417, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 1, metadata !416, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 1, metadata !416, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i32 0, metadata !417, metadata !DIExpression()), !dbg !415
  %13 = getelementptr inbounds float, float* %x, i64 3, !dbg !415
  call void @llvm.dbg.declare(metadata i64 0, metadata !417, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i32 0, metadata !418, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 0, metadata !418, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 2, metadata !419, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 2, metadata !419, metadata !DIExpression()), !dbg !415
  %14 = load float, float* %13, align 4, !dbg !415, !tbaa !420
  call void @llvm.dbg.declare(metadata i64 1, metadata !418, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 1, metadata !418, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 2, metadata !419, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 2, metadata !419, metadata !DIExpression()), !dbg !415
  %15 = getelementptr inbounds float, float* %x, i64 4, !dbg !415
  %16 = load float, float* %15, align 16, !dbg !415, !tbaa !420
  call void @llvm.dbg.declare(metadata i64 2, metadata !418, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 2, metadata !418, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 2, metadata !419, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 2, metadata !419, metadata !DIExpression()), !dbg !415
  %17 = getelementptr inbounds float, float* %x, i64 5, !dbg !415
  %18 = load float, float* %17, align 4, !dbg !415, !tbaa !420
  call void @llvm.dbg.declare(metadata i64 3, metadata !418, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 1, metadata !417, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 1, metadata !417, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i32 0, metadata !418, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 0, metadata !418, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 3, metadata !419, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 3, metadata !419, metadata !DIExpression()), !dbg !415
  %19 = insertelement <4 x float> poison, float %0, i64 0, !dbg !415
  %20 = insertelement <4 x float> %19, float %14, i64 1, !dbg !415
  %shuffle12 = shufflevector <4 x float> %20, <4 x float> poison, <4 x i32> <i32 0, i32 0, i32 1, i32 1>, !dbg !415
  %21 = call <4 x float> @llvm.fmuladd.v4f32(<4 x float> %shuffle12, <4 x float> %shuffle13, <4 x float> zeroinitializer), !dbg !415
  call void @llvm.dbg.declare(metadata i64 1, metadata !418, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 1, metadata !418, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 3, metadata !419, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 3, metadata !419, metadata !DIExpression()), !dbg !415
  %22 = insertelement <4 x float> poison, float %2, i64 0, !dbg !415
  %23 = insertelement <4 x float> %22, float %16, i64 1, !dbg !415
  %shuffle10 = shufflevector <4 x float> %23, <4 x float> poison, <4 x i32> <i32 0, i32 0, i32 1, i32 1>, !dbg !415
  %24 = call <4 x float> @llvm.fmuladd.v4f32(<4 x float> %shuffle10, <4 x float> %shuffle11, <4 x float> %21), !dbg !415
  call void @llvm.dbg.declare(metadata i64 2, metadata !418, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 2, metadata !418, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 3, metadata !419, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 3, metadata !419, metadata !DIExpression()), !dbg !415
  %25 = insertelement <4 x float> poison, float %5, i64 0, !dbg !415
  %26 = insertelement <4 x float> %25, float %18, i64 1, !dbg !415
  %shuffle = shufflevector <4 x float> %26, <4 x float> poison, <4 x i32> <i32 0, i32 0, i32 1, i32 1>, !dbg !415
  %27 = call <4 x float> @llvm.fmuladd.v4f32(<4 x float> %shuffle, <4 x float> %shuffle9, <4 x float> %24), !dbg !415
  call void @llvm.dbg.declare(metadata i64 3, metadata !418, metadata !DIExpression()), !dbg !415
  %28 = bitcast float* %matmul to <4 x float>*, !dbg !415
  store <4 x float> %27, <4 x float>* %28, align 64, !dbg !415, !tbaa !424
  call void @llvm.dbg.declare(metadata i64 2, metadata !417, metadata !DIExpression()), !dbg !415
  call void @llvm.dbg.declare(metadata i64 2, metadata !416, metadata !DIExpression()), !dbg !415
  ret void, !dbg !415
}

; Function Attrs: nofree noinline norecurse nosync nounwind
define internal fastcc void @relu_compute_(float* noalias nocapture writeonly align 64 %compute, float* noalias nocapture readonly align 64 %gv1) unnamed_addr #4 !dbg !426 {
entry:
  call void @llvm.dbg.value(metadata float* %compute, metadata !430, metadata !DIExpression()), !dbg !432
  call void @llvm.dbg.value(metadata float* %gv1, metadata !431, metadata !DIExpression()), !dbg !432
  call void @llvm.dbg.declare(metadata i32 0, metadata !433, metadata !DIExpression()), !dbg !432
  call void @llvm.dbg.declare(metadata i64 0, metadata !433, metadata !DIExpression()), !dbg !432
  call void @llvm.dbg.declare(metadata i32 0, metadata !434, metadata !DIExpression()), !dbg !432
  call void @llvm.dbg.declare(metadata i64 0, metadata !434, metadata !DIExpression()), !dbg !432
  call void @llvm.dbg.declare(metadata i64 0, metadata !435, metadata !DIExpression()), !dbg !432
  call void @llvm.dbg.declare(metadata i64 0, metadata !435, metadata !DIExpression()), !dbg !432
  call void @llvm.dbg.declare(metadata i64 1, metadata !434, metadata !DIExpression()), !dbg !432
  call void @llvm.dbg.declare(metadata i64 1, metadata !434, metadata !DIExpression()), !dbg !432
  call void @llvm.dbg.declare(metadata i64 1, metadata !435, metadata !DIExpression()), !dbg !432
  call void @llvm.dbg.declare(metadata i64 1, metadata !435, metadata !DIExpression()), !dbg !432
  call void @llvm.dbg.declare(metadata i64 2, metadata !434, metadata !DIExpression()), !dbg !432
  call void @llvm.dbg.declare(metadata i64 1, metadata !433, metadata !DIExpression()), !dbg !432
  call void @llvm.dbg.declare(metadata i64 1, metadata !433, metadata !DIExpression()), !dbg !432
  call void @llvm.dbg.declare(metadata i32 0, metadata !434, metadata !DIExpression()), !dbg !432
  call void @llvm.dbg.declare(metadata i64 0, metadata !434, metadata !DIExpression()), !dbg !432
  call void @llvm.dbg.declare(metadata i64 2, metadata !435, metadata !DIExpression()), !dbg !432
  call void @llvm.dbg.declare(metadata i64 2, metadata !435, metadata !DIExpression()), !dbg !432
  call void @llvm.dbg.declare(metadata i64 1, metadata !434, metadata !DIExpression()), !dbg !432
  call void @llvm.dbg.declare(metadata i64 1, metadata !434, metadata !DIExpression()), !dbg !432
  call void @llvm.dbg.declare(metadata i64 3, metadata !435, metadata !DIExpression()), !dbg !432
  call void @llvm.dbg.declare(metadata i64 3, metadata !435, metadata !DIExpression()), !dbg !432
  %0 = bitcast float* %gv1 to <4 x float>*, !dbg !432
  %1 = load <4 x float>, <4 x float>* %0, align 64, !dbg !432, !tbaa !436
  %2 = fcmp ogt <4 x float> %1, zeroinitializer, !dbg !432
  %3 = select <4 x i1> %2, <4 x float> %1, <4 x float> zeroinitializer, !dbg !432
  %4 = bitcast float* %compute to <4 x float>*, !dbg !432
  store <4 x float> %3, <4 x float>* %4, align 64, !dbg !432, !tbaa !438
  call void @llvm.dbg.declare(metadata i64 2, metadata !434, metadata !DIExpression()), !dbg !432
  call void @llvm.dbg.declare(metadata i64 2, metadata !433, metadata !DIExpression()), !dbg !432
  ret void, !dbg !432
}

; Function Attrs: nofree nosync nounwind readnone
define weak dso_local i16 @__truncsfhf2(float %a0) local_unnamed_addr #6 section ".text.tvm.fp16.conv" {
b0:
  %v0 = bitcast float %a0 to i32
  %v1 = and i32 %v0, 2147483647
  %v2 = add nsw i32 %v1, -947912704
  %v3 = add nsw i32 %v1, -1199570944
  %v4 = icmp ult i32 %v2, %v3
  br i1 %v4, label %b1, label %b5

b1:                                               ; preds = %b0
  %v5 = lshr i32 %v0, 13
  %v6 = and i32 %v5, 65535
  %v7 = add nuw nsw i32 %v6, -114688
  %v8 = and i32 %v0, 8191
  %v9 = icmp ugt i32 %v8, 4096
  br i1 %v9, label %b2, label %b3

b2:                                               ; preds = %b1
  %v10 = add nuw nsw i32 %v6, -114687
  br label %b13

b3:                                               ; preds = %b1
  %v11 = icmp eq i32 %v8, 4096
  br i1 %v11, label %b4, label %b13

b4:                                               ; preds = %b3
  %v12 = and i32 %v7, 65535
  %v13 = and i32 %v5, 1
  %v14 = add nuw nsw i32 %v12, %v13
  br label %b13

b5:                                               ; preds = %b0
  %v15 = icmp ugt i32 %v1, 2139095040
  br i1 %v15, label %b6, label %b7

b6:                                               ; preds = %b5
  %v16 = lshr i32 %v0, 13
  %v17 = and i32 %v16, 511
  %v18 = or i32 %v17, 32256
  br label %b13

b7:                                               ; preds = %b5
  %v19 = icmp ugt i32 %v1, 1199570943
  br i1 %v19, label %b13, label %b8

b8:                                               ; preds = %b7
  %v20 = icmp ult i32 %v1, 754974720
  br i1 %v20, label %b13, label %b9

b9:                                               ; preds = %b8
  %v21 = lshr i32 %v1, 23
  %v22 = sub nsw i32 113, %v21
  %v23 = and i32 %v0, 8388607
  %v24 = or i32 %v23, 8388608
  %v25 = add nsw i32 %v21, -81
  %v26 = shl i32 %v24, %v25
  %v27 = icmp ne i32 %v26, 0
  %v28 = lshr i32 %v24, %v22
  %v29 = zext i1 %v27 to i32
  %v30 = lshr i32 %v28, 13
  %v31 = and i32 %v28, 8191
  %v32 = or i32 %v31, %v29
  %v33 = icmp ugt i32 %v32, 4096
  br i1 %v33, label %b10, label %b11

b10:                                              ; preds = %b9
  %v34 = add nuw nsw i32 %v30, 1
  br label %b13

b11:                                              ; preds = %b9
  %v35 = icmp eq i32 %v32, 4096
  br i1 %v35, label %b12, label %b13

b12:                                              ; preds = %b11
  %v36 = and i32 %v30, 1
  %v37 = add nuw nsw i32 %v36, %v30
  br label %b13

b13:                                              ; preds = %b12, %b11, %b10, %b8, %b7, %b6, %b4, %b3, %b2
  %v38 = phi i32 [ %v18, %b6 ], [ %v10, %b2 ], [ %v14, %b4 ], [ %v7, %b3 ], [ 31744, %b7 ], [ 0, %b8 ], [ %v34, %b10 ], [ %v37, %b12 ], [ %v30, %b11 ]
  %v39 = lshr i32 %v0, 16
  %v40 = and i32 %v39, 32768
  %v41 = or i32 %v38, %v40
  %vlast = trunc i32 %v41 to i16
  ret i16 %vlast
}

; Function Attrs: nofree nosync nounwind readnone
define weak dso_local float @__extendhfsf2(i16 %a0) local_unnamed_addr #6 section ".text.tvm.fp16.conv" {
b0:
  %v1 = and i16 %a0, 32767
  %v2 = zext i16 %v1 to i32
  %v3 = add nsw i16 %v1, -1024
  %v4 = icmp ult i16 %v3, 30720
  br i1 %v4, label %b1, label %b2

b1:                                               ; preds = %b0
  %v5 = shl nuw nsw i32 %v2, 13
  %v6 = add nuw nsw i32 %v5, 939524096
  br label %b6

b2:                                               ; preds = %b0
  %v7 = icmp ugt i16 %v1, 31743
  br i1 %v7, label %b3, label %b4

b3:                                               ; preds = %b2
  %v8 = shl nuw nsw i32 %v2, 13
  %v9 = or i32 %v8, 2139095040
  br label %b6

b4:                                               ; preds = %b2
  %v10 = icmp eq i16 %v1, 0
  br i1 %v10, label %b6, label %b5

b5:                                               ; preds = %b4
  %v11 = icmp ult i16 %v1, 256
  %v12 = lshr i32 %v2, 8
  %v13 = select i1 %v11, i32 %v2, i32 %v12
  %v14 = select i1 %v11, i32 32, i32 24
  %v15 = icmp ult i32 %v13, 16
  %v16 = lshr i32 %v13, 4
  %v17 = add nsw i32 %v14, -4
  %v18 = select i1 %v15, i32 %v13, i32 %v16
  %v19 = select i1 %v15, i32 %v14, i32 %v17
  %v20 = icmp ult i32 %v18, 4
  %v21 = lshr i32 %v18, 2
  %v22 = add nsw i32 %v19, -2
  %v23 = select i1 %v20, i32 %v18, i32 %v21
  %v24 = select i1 %v20, i32 %v19, i32 %v22
  %v25 = icmp ult i32 %v23, 2
  %v26 = sub nsw i32 0, %v23
  %v27 = select i1 %v25, i32 %v26, i32 -2
  %v28 = add nsw i32 %v27, %v24
  %v29 = add nsw i32 %v28, -8
  %v30 = shl i32 %v2, %v29
  %v31 = xor i32 %v30, 8388608
  %v32.neg = mul i32 %v28, -8388608
  %v33 = add i32 %v32.neg, 1124073472
  %v34 = or i32 %v31, %v33
  br label %b6

b6:                                               ; preds = %b5, %b4, %b3, %b1
  %v35 = phi i32 [ %v6, %b1 ], [ %v9, %b3 ], [ %v34, %b5 ], [ 0, %b4 ]
  %v36 = and i16 %a0, -32768
  %v37 = zext i16 %v36 to i32
  %v38 = shl nuw i32 %v37, 16
  %v39 = or i32 %v35, %v38
  %v40 = bitcast i32 %v39 to float
  ret float %v40
}

; Function Attrs: mustprogress nofree nosync nounwind readnone speculatable willreturn
declare void @llvm.dbg.value(metadata, metadata, metadata) #1

; Function Attrs: nofree nosync nounwind readnone speculatable willreturn
declare <4 x float> @llvm.fmuladd.v4f32(<4 x float>, <4 x float>, <4 x float>) #7

attributes #0 = { "target-cpu"="generic" }
attributes #1 = { mustprogress nofree nosync nounwind readnone speculatable willreturn }
attributes #2 = { noinline "target-cpu"="generic" }
attributes #3 = { inaccessiblememonly mustprogress nofree nosync nounwind willreturn }
attributes #4 = { nofree noinline norecurse nosync nounwind "target-cpu"="generic" }
attributes #5 = { nofree noinline nosync nounwind "target-cpu"="generic" }
attributes #6 = { nofree nosync nounwind readnone "target-cpu"="generic" "target-features" }
attributes #7 = { nofree nosync nounwind readnone speculatable willreturn }

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3, !4}

!0 = distinct !DICompileUnit(language: DW_LANG_C, file: !1, producer: "TVM", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
!1 = !DIFile(filename: "IRModule.CodeGenLLVM", directory: ".")
!2 = !{i32 2, !"tvm_target", !"llvm -mtriple=x86_64-pc-linux-gnu"}
!3 = !{i32 4, !"Debug Info Version", i32 3}
!4 = !{i32 4, !"Dwarf Version", i32 4}
!5 = distinct !DISubprogram(name: "__vmtir__main", scope: !1, file: !1, type: !6, flags: DIFlagPrototyped, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition | DISPFlagOptimized, unit: !0, retainedNodes: !11)
!6 = !DISubroutineType(types: !7)
!7 = !{!8, !9, !10, !8, !9, !10, !9}
!8 = !DIBasicType(name: "int32", size: 32, encoding: DW_ATE_signed)
!9 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null)
!10 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !8)
!11 = !{!12, !13, !14, !15, !16, !17}
!12 = !DILocalVariable(name: "args", arg: 1, scope: !5, file: !1, type: !9)
!13 = !DILocalVariable(name: "arg_type_ids", arg: 2, scope: !5, file: !1, type: !10)
!14 = !DILocalVariable(name: "num_args", arg: 3, scope: !5, file: !1, type: !8)
!15 = !DILocalVariable(name: "out_ret_value", arg: 4, scope: !5, file: !1, type: !9)
!16 = !DILocalVariable(name: "out_ret_tcode", arg: 5, scope: !5, file: !1, type: !10)
!17 = !DILocalVariable(name: "resource_handle", arg: 6, scope: !5, file: !1, type: !9)
!18 = !DILocation(line: 0, scope: !5)
!19 = !DILocalVariable(name: "stack_tcode", scope: !5, file: !1, type: !10)
!20 = !DILocalVariable(name: "stack_value", scope: !5, file: !1, type: !9)
!21 = !{!"branch_weights", i32 1048576, i32 1}
!22 = !{!23, !23, i64 0}
!23 = !{!"ctx_ptr", !24, i64 0}
!24 = !{!"tvm-tbaa"}
!25 = !{!"branch_weights", i32 1, i32 1048576}
!26 = !{!27, !27, i64 0}
!27 = !{!"0x309c6e0.w4.b0", !28, i64 0}
!28 = !{!"0x309c6e0.w8.b0", !29, i64 0}
!29 = !{!"0x309c6e0.w16.b0", !30, i64 0}
!30 = !{!"0x309c6e0.w32.b0", !31, i64 0}
!31 = !{!"0x309c6e0.w64.b0", !32, i64 0}
!32 = !{!"0x309c6e0.w128.b0", !33, i64 0}
!33 = !{!"0x309c6e0.w256.b0", !34, i64 0}
!34 = !{!"0x309c6e0.w512.b0", !35, i64 0}
!35 = !{!"0x309c6e0.w1024.b0", !36, i64 0}
!36 = !{!"0x309c6e0", !24, i64 0}
!37 = !DILocalVariable(name: "ctx_ptr.code", scope: !5, file: !1, type: !8)
!38 = !{!39, !39, i64 0}
!39 = !{!"0x309c6e0.w4.b4", !28, i64 0}
!40 = !DILocalVariable(name: "r.code", scope: !5, file: !1, type: !8)
!41 = !{!42, !42, i64 0}
!42 = !{!"0x309c6e0.w4.b8", !43, i64 0}
!43 = !{!"0x309c6e0.w8.b8", !29, i64 0}
!44 = !DILocalVariable(name: "c.code", scope: !5, file: !1, type: !8)
!45 = !{!46, !46, i64 0}
!46 = !{!"0x309c6e0.w4.b12", !43, i64 0}
!47 = !DILocalVariable(name: "f.code", scope: !5, file: !1, type: !8)
!48 = !DILocalVariable(name: "ctx_ptr", scope: !5, file: !1, type: !9)
!49 = !DILocalVariable(name: "r", scope: !5, file: !1, type: !9)
!50 = !DILocalVariable(name: "c", scope: !5, file: !1, type: !9)
!51 = !DILocalVariable(name: "f", scope: !5, file: !1, type: !9)
!52 = distinct !DISubprogram(name: "add", scope: !1, file: !1, type: !6, flags: DIFlagPrototyped, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition | DISPFlagOptimized, unit: !0, retainedNodes: !53)
!53 = !{!54, !55, !56, !57, !58, !59}
!54 = !DILocalVariable(name: "args", arg: 1, scope: !52, file: !1, type: !9)
!55 = !DILocalVariable(name: "arg_type_ids", arg: 2, scope: !52, file: !1, type: !10)
!56 = !DILocalVariable(name: "num_args", arg: 3, scope: !52, file: !1, type: !8)
!57 = !DILocalVariable(name: "out_ret_value", arg: 4, scope: !52, file: !1, type: !9)
!58 = !DILocalVariable(name: "out_ret_tcode", arg: 5, scope: !52, file: !1, type: !10)
!59 = !DILocalVariable(name: "resource_handle", arg: 6, scope: !52, file: !1, type: !9)
!60 = !DILocation(line: 0, scope: !52)
!61 = !{!62, !62, i64 0}
!62 = !{!"0x3287d00.w4.b0", !63, i64 0}
!63 = !{!"0x3287d00.w8.b0", !64, i64 0}
!64 = !{!"0x3287d00.w16.b0", !65, i64 0}
!65 = !{!"0x3287d00.w32.b0", !66, i64 0}
!66 = !{!"0x3287d00.w64.b0", !67, i64 0}
!67 = !{!"0x3287d00.w128.b0", !68, i64 0}
!68 = !{!"0x3287d00.w256.b0", !69, i64 0}
!69 = !{!"0x3287d00.w512.b0", !70, i64 0}
!70 = !{!"0x3287d00.w1024.b0", !71, i64 0}
!71 = !{!"0x3287d00", !24, i64 0}
!72 = !DILocalVariable(name: "var_c.code", scope: !52, file: !1, type: !8)
!73 = !{!74, !74, i64 0}
!74 = !{!"0x3287d00.w4.b4", !63, i64 0}
!75 = !DILocalVariable(name: "var_b.code", scope: !52, file: !1, type: !8)
!76 = !{!77, !77, i64 0}
!77 = !{!"0x3287d00.w4.b8", !78, i64 0}
!78 = !{!"0x3287d00.w8.b8", !64, i64 0}
!79 = !DILocalVariable(name: "var_T_add.code", scope: !52, file: !1, type: !8)
!80 = !DILocalVariable(name: "var_c", scope: !52, file: !1, type: !9)
!81 = !DILocalVariable(name: "var_b", scope: !52, file: !1, type: !9)
!82 = !DILocalVariable(name: "var_T_add", scope: !52, file: !1, type: !9)
!83 = !DILocalVariable(name: "add.var_c.shape", scope: !52, file: !1, type: !84)
!84 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !85)
!85 = !DIBasicType(name: "int64", size: 64, encoding: DW_ATE_signed)
!86 = !DILocalVariable(name: "add.var_c.strides", scope: !52, file: !1, type: !84)
!87 = !DILocalVariable(name: "dev_id", scope: !52, file: !1, type: !8)
!88 = !DILocalVariable(name: "c", scope: !52, file: !1, type: !89)
!89 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !90)
!90 = !DIBasicType(name: "float32", size: 32, encoding: DW_ATE_float)
!91 = !DILocalVariable(name: "add.var_b.shape", scope: !52, file: !1, type: !84)
!92 = !DILocalVariable(name: "add.var_b.strides", scope: !52, file: !1, type: !84)
!93 = !DILocalVariable(name: "b", scope: !52, file: !1, type: !89)
!94 = !DILocalVariable(name: "add.var_T_add.shape", scope: !52, file: !1, type: !84)
!95 = !DILocalVariable(name: "add.var_T_add.strides", scope: !52, file: !1, type: !84)
!96 = !DILocalVariable(name: "T_add", scope: !52, file: !1, type: !89)
!97 = !{!98, !98, i64 0}
!98 = !{!"0x3198370.w8.b0", !99, i64 0}
!99 = !{!"0x3198370.w16.b0", !100, i64 0}
!100 = !{!"0x3198370.w32.b0", !101, i64 0}
!101 = !{!"0x3198370.w64.b0", !102, i64 0}
!102 = !{!"0x3198370.w128.b0", !103, i64 0}
!103 = !{!"0x3198370.w256.b0", !104, i64 0}
!104 = !{!"0x3198370.w512.b0", !105, i64 0}
!105 = !{!"0x3198370.w1024.b0", !106, i64 0}
!106 = !{!"0x3198370", !24, i64 0}
!107 = !{!108, !108, i64 0}
!108 = !{!"0x3198370.w8.b8", !99, i64 0}
!109 = !{!110, !110, i64 0}
!110 = !{!"0x2fe2580.w8.b0", !111, i64 0}
!111 = !{!"0x2fe2580.w16.b0", !112, i64 0}
!112 = !{!"0x2fe2580.w32.b0", !113, i64 0}
!113 = !{!"0x2fe2580.w64.b0", !114, i64 0}
!114 = !{!"0x2fe2580.w128.b0", !115, i64 0}
!115 = !{!"0x2fe2580.w256.b0", !116, i64 0}
!116 = !{!"0x2fe2580.w512.b0", !117, i64 0}
!117 = !{!"0x2fe2580.w1024.b0", !118, i64 0}
!118 = !{!"0x2fe2580", !24, i64 0}
!119 = !{!120, !120, i64 0}
!120 = !{!"0x2fe2580.w8.b8", !111, i64 0}
!121 = !{!122, !122, i64 0}
!122 = !{!"0x2fd5970.w8.b0", !123, i64 0}
!123 = !{!"0x2fd5970.w16.b0", !124, i64 0}
!124 = !{!"0x2fd5970.w32.b0", !125, i64 0}
!125 = !{!"0x2fd5970.w64.b0", !126, i64 0}
!126 = !{!"0x2fd5970.w128.b0", !127, i64 0}
!127 = !{!"0x2fd5970.w256.b0", !128, i64 0}
!128 = !{!"0x2fd5970.w512.b0", !129, i64 0}
!129 = !{!"0x2fd5970.w1024.b0", !130, i64 0}
!130 = !{!"0x2fd5970", !24, i64 0}
!131 = !{!132, !132, i64 0}
!132 = !{!"0x3191e20.w8.b0", !133, i64 0}
!133 = !{!"0x3191e20.w16.b0", !134, i64 0}
!134 = !{!"0x3191e20.w32.b0", !135, i64 0}
!135 = !{!"0x3191e20.w64.b0", !136, i64 0}
!136 = !{!"0x3191e20.w128.b0", !137, i64 0}
!137 = !{!"0x3191e20.w256.b0", !138, i64 0}
!138 = !{!"0x3191e20.w512.b0", !139, i64 0}
!139 = !{!"0x3191e20.w1024.b0", !140, i64 0}
!140 = !{!"0x3191e20", !24, i64 0}
!141 = !{!142, !142, i64 0}
!142 = !{!"0x2f9ef80.w8.b0", !143, i64 0}
!143 = !{!"0x2f9ef80.w16.b0", !144, i64 0}
!144 = !{!"0x2f9ef80.w32.b0", !145, i64 0}
!145 = !{!"0x2f9ef80.w64.b0", !146, i64 0}
!146 = !{!"0x2f9ef80.w128.b0", !147, i64 0}
!147 = !{!"0x2f9ef80.w256.b0", !148, i64 0}
!148 = !{!"0x2f9ef80.w512.b0", !149, i64 0}
!149 = !{!"0x2f9ef80.w1024.b0", !150, i64 0}
!150 = !{!"0x2f9ef80", !24, i64 0}
!151 = !{!152, !152, i64 0}
!152 = !{!"0x2f9ef80.w8.b8", !143, i64 0}
!153 = !{!154, !154, i64 0}
!154 = !{!"0x2fc9f00.w8.b0", !155, i64 0}
!155 = !{!"0x2fc9f00.w16.b0", !156, i64 0}
!156 = !{!"0x2fc9f00.w32.b0", !157, i64 0}
!157 = !{!"0x2fc9f00.w64.b0", !158, i64 0}
!158 = !{!"0x2fc9f00.w128.b0", !159, i64 0}
!159 = !{!"0x2fc9f00.w256.b0", !160, i64 0}
!160 = !{!"0x2fc9f00.w512.b0", !161, i64 0}
!161 = !{!"0x2fc9f00.w1024.b0", !162, i64 0}
!162 = !{!"0x2fc9f00", !24, i64 0}
!163 = !{!164, !164, i64 0}
!164 = !{!"0x2fc9f00.w8.b8", !155, i64 0}
!165 = distinct !DISubprogram(name: "matmul", scope: !1, file: !1, type: !6, flags: DIFlagPrototyped, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition | DISPFlagOptimized, unit: !0, retainedNodes: !166)
!166 = !{!167, !168, !169, !170, !171, !172}
!167 = !DILocalVariable(name: "args", arg: 1, scope: !165, file: !1, type: !9)
!168 = !DILocalVariable(name: "arg_type_ids", arg: 2, scope: !165, file: !1, type: !10)
!169 = !DILocalVariable(name: "num_args", arg: 3, scope: !165, file: !1, type: !8)
!170 = !DILocalVariable(name: "out_ret_value", arg: 4, scope: !165, file: !1, type: !9)
!171 = !DILocalVariable(name: "out_ret_tcode", arg: 5, scope: !165, file: !1, type: !10)
!172 = !DILocalVariable(name: "resource_handle", arg: 6, scope: !165, file: !1, type: !9)
!173 = !DILocation(line: 0, scope: !165)
!174 = !{!175, !175, i64 0}
!175 = !{!"0x30c32c0.w4.b0", !176, i64 0}
!176 = !{!"0x30c32c0.w8.b0", !177, i64 0}
!177 = !{!"0x30c32c0.w16.b0", !178, i64 0}
!178 = !{!"0x30c32c0.w32.b0", !179, i64 0}
!179 = !{!"0x30c32c0.w64.b0", !180, i64 0}
!180 = !{!"0x30c32c0.w128.b0", !181, i64 0}
!181 = !{!"0x30c32c0.w256.b0", !182, i64 0}
!182 = !{!"0x30c32c0.w512.b0", !183, i64 0}
!183 = !{!"0x30c32c0.w1024.b0", !184, i64 0}
!184 = !{!"0x30c32c0", !24, i64 0}
!185 = !DILocalVariable(name: "var_x.code", scope: !165, file: !1, type: !8)
!186 = !{!187, !187, i64 0}
!187 = !{!"0x30c32c0.w4.b4", !176, i64 0}
!188 = !DILocalVariable(name: "var_w.code", scope: !165, file: !1, type: !8)
!189 = !{!190, !190, i64 0}
!190 = !{!"0x30c32c0.w4.b8", !191, i64 0}
!191 = !{!"0x30c32c0.w8.b8", !177, i64 0}
!192 = !DILocalVariable(name: "var_matmul.code", scope: !165, file: !1, type: !8)
!193 = !DILocalVariable(name: "var_x", scope: !165, file: !1, type: !9)
!194 = !DILocalVariable(name: "var_w", scope: !165, file: !1, type: !9)
!195 = !DILocalVariable(name: "var_matmul", scope: !165, file: !1, type: !9)
!196 = !DILocalVariable(name: "matmul.var_x.shape", scope: !165, file: !1, type: !84)
!197 = !DILocalVariable(name: "matmul.var_x.strides", scope: !165, file: !1, type: !84)
!198 = !DILocalVariable(name: "dev_id", scope: !165, file: !1, type: !8)
!199 = !DILocalVariable(name: "x", scope: !165, file: !1, type: !89)
!200 = !DILocalVariable(name: "matmul.var_w.shape", scope: !165, file: !1, type: !84)
!201 = !DILocalVariable(name: "matmul.var_w.strides", scope: !165, file: !1, type: !84)
!202 = !DILocalVariable(name: "w", scope: !165, file: !1, type: !89)
!203 = !DILocalVariable(name: "matmul.var_matmul.shape", scope: !165, file: !1, type: !84)
!204 = !DILocalVariable(name: "matmul.var_matmul.strides", scope: !165, file: !1, type: !84)
!205 = !DILocalVariable(name: "matmul", scope: !165, file: !1, type: !89)
!206 = !{!207, !207, i64 0}
!207 = !{!"0x2b60d30.w8.b0", !208, i64 0}
!208 = !{!"0x2b60d30.w16.b0", !209, i64 0}
!209 = !{!"0x2b60d30.w32.b0", !210, i64 0}
!210 = !{!"0x2b60d30.w64.b0", !211, i64 0}
!211 = !{!"0x2b60d30.w128.b0", !212, i64 0}
!212 = !{!"0x2b60d30.w256.b0", !213, i64 0}
!213 = !{!"0x2b60d30.w512.b0", !214, i64 0}
!214 = !{!"0x2b60d30.w1024.b0", !215, i64 0}
!215 = !{!"0x2b60d30", !24, i64 0}
!216 = !{!217, !217, i64 0}
!217 = !{!"0x2b60d30.w8.b8", !208, i64 0}
!218 = !{!219, !219, i64 0}
!219 = !{!"0x2f98d30.w8.b0", !220, i64 0}
!220 = !{!"0x2f98d30.w16.b0", !221, i64 0}
!221 = !{!"0x2f98d30.w32.b0", !222, i64 0}
!222 = !{!"0x2f98d30.w64.b0", !223, i64 0}
!223 = !{!"0x2f98d30.w128.b0", !224, i64 0}
!224 = !{!"0x2f98d30.w256.b0", !225, i64 0}
!225 = !{!"0x2f98d30.w512.b0", !226, i64 0}
!226 = !{!"0x2f98d30.w1024.b0", !227, i64 0}
!227 = !{!"0x2f98d30", !24, i64 0}
!228 = !{!229, !229, i64 0}
!229 = !{!"0x2f98d30.w8.b8", !220, i64 0}
!230 = !{!231, !231, i64 0}
!231 = !{!"0x2fa3550.w8.b0", !232, i64 0}
!232 = !{!"0x2fa3550.w16.b0", !233, i64 0}
!233 = !{!"0x2fa3550.w32.b0", !234, i64 0}
!234 = !{!"0x2fa3550.w64.b0", !235, i64 0}
!235 = !{!"0x2fa3550.w128.b0", !236, i64 0}
!236 = !{!"0x2fa3550.w256.b0", !237, i64 0}
!237 = !{!"0x2fa3550.w512.b0", !238, i64 0}
!238 = !{!"0x2fa3550.w1024.b0", !239, i64 0}
!239 = !{!"0x2fa3550", !24, i64 0}
!240 = !{!241, !241, i64 0}
!241 = !{!"0x2fa3550.w8.b8", !232, i64 0}
!242 = !{!243, !243, i64 0}
!243 = !{!"0x2ede160.w8.b0", !244, i64 0}
!244 = !{!"0x2ede160.w16.b0", !245, i64 0}
!245 = !{!"0x2ede160.w32.b0", !246, i64 0}
!246 = !{!"0x2ede160.w64.b0", !247, i64 0}
!247 = !{!"0x2ede160.w128.b0", !248, i64 0}
!248 = !{!"0x2ede160.w256.b0", !249, i64 0}
!249 = !{!"0x2ede160.w512.b0", !250, i64 0}
!250 = !{!"0x2ede160.w1024.b0", !251, i64 0}
!251 = !{!"0x2ede160", !24, i64 0}
!252 = !{!253, !253, i64 0}
!253 = !{!"0x2ede160.w8.b8", !244, i64 0}
!254 = !{!255, !255, i64 0}
!255 = !{!"0x31fc600.w8.b0", !256, i64 0}
!256 = !{!"0x31fc600.w16.b0", !257, i64 0}
!257 = !{!"0x31fc600.w32.b0", !258, i64 0}
!258 = !{!"0x31fc600.w64.b0", !259, i64 0}
!259 = !{!"0x31fc600.w128.b0", !260, i64 0}
!260 = !{!"0x31fc600.w256.b0", !261, i64 0}
!261 = !{!"0x31fc600.w512.b0", !262, i64 0}
!262 = !{!"0x31fc600.w1024.b0", !263, i64 0}
!263 = !{!"0x31fc600", !24, i64 0}
!264 = !{!265, !265, i64 0}
!265 = !{!"0x31fc600.w8.b8", !256, i64 0}
!266 = !{!267, !267, i64 0}
!267 = !{!"0x31b5b80.w8.b0", !268, i64 0}
!268 = !{!"0x31b5b80.w16.b0", !269, i64 0}
!269 = !{!"0x31b5b80.w32.b0", !270, i64 0}
!270 = !{!"0x31b5b80.w64.b0", !271, i64 0}
!271 = !{!"0x31b5b80.w128.b0", !272, i64 0}
!272 = !{!"0x31b5b80.w256.b0", !273, i64 0}
!273 = !{!"0x31b5b80.w512.b0", !274, i64 0}
!274 = !{!"0x31b5b80.w1024.b0", !275, i64 0}
!275 = !{!"0x31b5b80", !24, i64 0}
!276 = !{!277, !277, i64 0}
!277 = !{!"0x31b5b80.w8.b8", !268, i64 0}
!278 = distinct !DISubprogram(name: "relu", scope: !1, file: !1, type: !6, flags: DIFlagPrototyped, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition | DISPFlagOptimized, unit: !0, retainedNodes: !279)
!279 = !{!280, !281, !282, !283, !284, !285}
!280 = !DILocalVariable(name: "args", arg: 1, scope: !278, file: !1, type: !9)
!281 = !DILocalVariable(name: "arg_type_ids", arg: 2, scope: !278, file: !1, type: !10)
!282 = !DILocalVariable(name: "num_args", arg: 3, scope: !278, file: !1, type: !8)
!283 = !DILocalVariable(name: "out_ret_value", arg: 4, scope: !278, file: !1, type: !9)
!284 = !DILocalVariable(name: "out_ret_tcode", arg: 5, scope: !278, file: !1, type: !10)
!285 = !DILocalVariable(name: "resource_handle", arg: 6, scope: !278, file: !1, type: !9)
!286 = !DILocation(line: 0, scope: !278)
!287 = !{!288, !288, i64 0}
!288 = !{!"0x30ba740.w4.b0", !289, i64 0}
!289 = !{!"0x30ba740.w8.b0", !290, i64 0}
!290 = !{!"0x30ba740.w16.b0", !291, i64 0}
!291 = !{!"0x30ba740.w32.b0", !292, i64 0}
!292 = !{!"0x30ba740.w64.b0", !293, i64 0}
!293 = !{!"0x30ba740.w128.b0", !294, i64 0}
!294 = !{!"0x30ba740.w256.b0", !295, i64 0}
!295 = !{!"0x30ba740.w512.b0", !296, i64 0}
!296 = !{!"0x30ba740.w1024.b0", !297, i64 0}
!297 = !{!"0x30ba740", !24, i64 0}
!298 = !DILocalVariable(name: "var_gv1.code", scope: !278, file: !1, type: !8)
!299 = !{!300, !300, i64 0}
!300 = !{!"0x30ba740.w4.b4", !289, i64 0}
!301 = !DILocalVariable(name: "var_compute.code", scope: !278, file: !1, type: !8)
!302 = !DILocalVariable(name: "var_gv1", scope: !278, file: !1, type: !9)
!303 = !DILocalVariable(name: "var_compute", scope: !278, file: !1, type: !9)
!304 = !DILocalVariable(name: "relu.var_gv1.shape", scope: !278, file: !1, type: !84)
!305 = !DILocalVariable(name: "relu.var_gv1.strides", scope: !278, file: !1, type: !84)
!306 = !DILocalVariable(name: "dev_id", scope: !278, file: !1, type: !8)
!307 = !DILocalVariable(name: "gv1", scope: !278, file: !1, type: !89)
!308 = !DILocalVariable(name: "relu.var_compute.shape", scope: !278, file: !1, type: !84)
!309 = !DILocalVariable(name: "relu.var_compute.strides", scope: !278, file: !1, type: !84)
!310 = !DILocalVariable(name: "compute", scope: !278, file: !1, type: !89)
!311 = !{!312, !312, i64 0}
!312 = !{!"0x2f9ea30.w8.b0", !313, i64 0}
!313 = !{!"0x2f9ea30.w16.b0", !314, i64 0}
!314 = !{!"0x2f9ea30.w32.b0", !315, i64 0}
!315 = !{!"0x2f9ea30.w64.b0", !316, i64 0}
!316 = !{!"0x2f9ea30.w128.b0", !317, i64 0}
!317 = !{!"0x2f9ea30.w256.b0", !318, i64 0}
!318 = !{!"0x2f9ea30.w512.b0", !319, i64 0}
!319 = !{!"0x2f9ea30.w1024.b0", !320, i64 0}
!320 = !{!"0x2f9ea30", !24, i64 0}
!321 = !{!322, !322, i64 0}
!322 = !{!"0x2f9ea30.w8.b8", !313, i64 0}
!323 = !{!324, !324, i64 0}
!324 = !{!"0x2f64430.w8.b0", !325, i64 0}
!325 = !{!"0x2f64430.w16.b0", !326, i64 0}
!326 = !{!"0x2f64430.w32.b0", !327, i64 0}
!327 = !{!"0x2f64430.w64.b0", !328, i64 0}
!328 = !{!"0x2f64430.w128.b0", !329, i64 0}
!329 = !{!"0x2f64430.w256.b0", !330, i64 0}
!330 = !{!"0x2f64430.w512.b0", !331, i64 0}
!331 = !{!"0x2f64430.w1024.b0", !332, i64 0}
!332 = !{!"0x2f64430", !24, i64 0}
!333 = !{!334, !334, i64 0}
!334 = !{!"0x2f64430.w8.b8", !325, i64 0}
!335 = !{!336, !336, i64 0}
!336 = !{!"0x2ff2110.w8.b0", !337, i64 0}
!337 = !{!"0x2ff2110.w16.b0", !338, i64 0}
!338 = !{!"0x2ff2110.w32.b0", !339, i64 0}
!339 = !{!"0x2ff2110.w64.b0", !340, i64 0}
!340 = !{!"0x2ff2110.w128.b0", !341, i64 0}
!341 = !{!"0x2ff2110.w256.b0", !342, i64 0}
!342 = !{!"0x2ff2110.w512.b0", !343, i64 0}
!343 = !{!"0x2ff2110.w1024.b0", !344, i64 0}
!344 = !{!"0x2ff2110", !24, i64 0}
!345 = !{!346, !346, i64 0}
!346 = !{!"0x2ff2110.w8.b8", !337, i64 0}
!347 = !{!348, !348, i64 0}
!348 = !{!"0x32d76a0.w8.b0", !349, i64 0}
!349 = !{!"0x32d76a0.w16.b0", !350, i64 0}
!350 = !{!"0x32d76a0.w32.b0", !351, i64 0}
!351 = !{!"0x32d76a0.w64.b0", !352, i64 0}
!352 = !{!"0x32d76a0.w128.b0", !353, i64 0}
!353 = !{!"0x32d76a0.w256.b0", !354, i64 0}
!354 = !{!"0x32d76a0.w512.b0", !355, i64 0}
!355 = !{!"0x32d76a0.w1024.b0", !356, i64 0}
!356 = !{!"0x32d76a0", !24, i64 0}
!357 = !{!358, !358, i64 0}
!358 = !{!"0x32d76a0.w8.b8", !349, i64 0}
!359 = distinct !DISubprogram(name: "__vmtir__main_compute_", scope: !1, file: !1, type: !360, flags: DIFlagPrototyped, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition | DISPFlagOptimized, unit: !0, retainedNodes: !362)
!360 = !DISubroutineType(types: !361)
!361 = !{!8, !9, !9, !10, !9, !9}
!362 = !{!363, !364, !365, !366, !367}
!363 = !DILocalVariable(name: "r", arg: 1, scope: !359, file: !1, type: !9)
!364 = !DILocalVariable(name: "stack_value", arg: 2, scope: !359, file: !1, type: !9)
!365 = !DILocalVariable(name: "stack_tcode", arg: 3, scope: !359, file: !1, type: !10)
!366 = !DILocalVariable(name: "c", arg: 4, scope: !359, file: !1, type: !9)
!367 = !DILocalVariable(name: "ctx_ptr", arg: 5, scope: !359, file: !1, type: !9)
!368 = !DILocation(line: 0, scope: !359)
!369 = !{!370, !370, i64 0}
!370 = !{!"0x3287560.w4.b4", !371, i64 0}
!371 = !{!"0x3287560.w8.b0", !372, i64 0}
!372 = !{!"0x3287560.w16.b0", !373, i64 0}
!373 = !{!"0x3287560.w32.b0", !374, i64 0}
!374 = !{!"0x3287560.w64.b0", !375, i64 0}
!375 = !{!"0x3287560.w128.b0", !376, i64 0}
!376 = !{!"0x3287560.w256.b0", !377, i64 0}
!377 = !{!"0x3287560.w512.b0", !378, i64 0}
!378 = !{!"0x3287560.w1024.b0", !379, i64 0}
!379 = !{!"0x3287560", !24, i64 0}
!380 = !{!373, !373, i64 0}
!381 = !{!382, !382, i64 0}
!382 = !{!"0x3287560.w4.b20", !383, i64 0}
!383 = !{!"0x3287560.w8.b16", !384, i64 0}
!384 = !{!"0x3287560.w16.b16", !373, i64 0}
!385 = !{!386, !386, i64 0}
!386 = !{!"0x3287560.w4.b24", !387, i64 0}
!387 = !{!"0x3287560.w8.b24", !384, i64 0}
!388 = !{!389, !389, i64 0}
!389 = !{!"0x3287560.w4.b0", !371, i64 0}
!390 = !{!391, !391, i64 0}
!391 = !{!"0x3287560.w4.b8", !392, i64 0}
!392 = !{!"0x3287560.w8.b8", !372, i64 0}
!393 = distinct !DISubprogram(name: "add_compute_", scope: !1, file: !1, type: !394, flags: DIFlagPrototyped, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition | DISPFlagOptimized, unit: !0, retainedNodes: !396)
!394 = !DISubroutineType(types: !395)
!395 = !{!8, !89, !89, !89}
!396 = !{!397, !398, !399}
!397 = !DILocalVariable(name: "T_add", arg: 1, scope: !393, file: !1, type: !89)
!398 = !DILocalVariable(name: "c", arg: 2, scope: !393, file: !1, type: !89)
!399 = !DILocalVariable(name: "b", arg: 3, scope: !393, file: !1, type: !89)
!400 = !DILocation(line: 0, scope: !393)
!401 = !DILocalVariable(name: "ax0", scope: !393, file: !1, type: !8)
!402 = !DILocalVariable(name: "ax1", scope: !393, file: !1, type: !8)
!403 = !DILocalVariable(name: "cse_var_1", scope: !393, file: !1, type: !8)
!404 = !{!405, !405, i64 0}
!405 = !{!"0x2de2810", !24, i64 0}
!406 = !{!407, !407, i64 0}
!407 = !{!"0x2d8dcf0", !24, i64 0}
!408 = !{!409, !409, i64 0}
!409 = !{!"0x2fa2950", !24, i64 0}
!410 = distinct !DISubprogram(name: "matmul_compute_", scope: !1, file: !1, type: !394, flags: DIFlagPrototyped, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition | DISPFlagOptimized, unit: !0, retainedNodes: !411)
!411 = !{!412, !413, !414}
!412 = !DILocalVariable(name: "matmul", arg: 1, scope: !410, file: !1, type: !89)
!413 = !DILocalVariable(name: "x", arg: 2, scope: !410, file: !1, type: !89)
!414 = !DILocalVariable(name: "w", arg: 3, scope: !410, file: !1, type: !89)
!415 = !DILocation(line: 0, scope: !410)
!416 = !DILocalVariable(name: "i0", scope: !410, file: !1, type: !8)
!417 = !DILocalVariable(name: "i1", scope: !410, file: !1, type: !8)
!418 = !DILocalVariable(name: "k", scope: !410, file: !1, type: !8)
!419 = !DILocalVariable(name: "cse_var_1", scope: !410, file: !1, type: !8)
!420 = !{!421, !421, i64 0}
!421 = !{!"0x2af8830", !24, i64 0}
!422 = !{!423, !423, i64 0}
!423 = !{!"0x2e975d0", !24, i64 0}
!424 = !{!425, !425, i64 0}
!425 = !{!"0x2e40ad0", !24, i64 0}
!426 = distinct !DISubprogram(name: "relu_compute_", scope: !1, file: !1, type: !427, flags: DIFlagPrototyped, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition | DISPFlagOptimized, unit: !0, retainedNodes: !429)
!427 = !DISubroutineType(types: !428)
!428 = !{!8, !89, !89}
!429 = !{!430, !431}
!430 = !DILocalVariable(name: "compute", arg: 1, scope: !426, file: !1, type: !89)
!431 = !DILocalVariable(name: "gv1", arg: 2, scope: !426, file: !1, type: !89)
!432 = !DILocation(line: 0, scope: !426)
!433 = !DILocalVariable(name: "i0", scope: !426, file: !1, type: !8)
!434 = !DILocalVariable(name: "i1", scope: !426, file: !1, type: !8)
!435 = !DILocalVariable(name: "cse_var_1", scope: !426, file: !1, type: !8)
!436 = !{!437, !437, i64 0}
!437 = !{!"0x2b5f5e0", !24, i64 0}
!438 = !{!439, !439, i64 0}
!439 = !{!"0x2ee7ce0", !24, i64 0}
