module {
  tt.func public @row_id() -> i32 {
    %0 = tt.get_program_id x : i32
    tt.return %0 : i32
  }
}

