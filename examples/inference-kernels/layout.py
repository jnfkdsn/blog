"""No GPU needed. Enumerate scalar loads for the blocked layouts in chapter 3."""


def instructions(width, offset, warps, group):
    # offset in floats relative to an aligned row. group = consecutive items per lane.
    assert 0 <= width <= 256 and warps in (1,4) and group in (1,2,4)
    for base in range(0,256,32*warps*group):
        for warp in range(warps):
            for i in range(group):
                columns = [base+(32*warp+lane)*group+i for lane in range(32)]
                active = [j for j in columns if j<width]
                if active:
                    yield active, {(offset+j)//8 for j in active}


def sectors(width, offset, warps, group):
    touched, total, read = set(), 0, []
    for cols, request in instructions(width,offset,warps,group):
        read.extend(cols)
        touched.update(request)
        total += len(request)
    assert sorted(read) == list(range(width))
    return total,len(touched)


if __name__ == "__main__":
    for offset, stride in [(0,256),(1,256),(1,257)]:
        starts = [(offset+r*stride)*4%32 for r in range(8)]
        print("row offsets (bytes)",offset,stride,starts)
    print("warps group offset_in_floats : per-instruction sum, unique sectors")
    for args in [(1,1,0),(1,1,1),(1,4,0),(4,2,0),(4,1,0)]:
        w,g,o=args
        print(*args,":",*sectors(256,o,w,g))
