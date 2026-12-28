// Only test the MLIR 20.1.8 wrapper convention. No HIVM memory space or target.
!T = memref<?x?xf16, strided<[?, ?], offset: ?>>
func.func private @matmul_Xbias_Xdescale_XtransposeA_XtransposeB_TAhalf_TBhalf_TChalf(!T, !T, !T) attributes {llvm.emit_c_interface}
