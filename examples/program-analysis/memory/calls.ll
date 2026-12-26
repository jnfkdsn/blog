; One global location; calls have no other effect assumptions here.
@cell = external global i32
declare void @look() readonly
declare void @put() writeonly
declare void @opaque()

define i32 @reader() {
entry:
  store i32 7, i32* @cell
  call void @look()
  %v = load i32, i32* @cell
  ret i32 %v
}

define i32 @writer() {
entry:
  store i32 7, i32* @cell
  call void @put()
  %v = load i32, i32* @cell
  ret i32 %v
}

define i32 @unknown() {
entry:
  store i32 7, i32* @cell
  call void @opaque()
  %v = load i32, i32* @cell
  ret i32 %v
}
