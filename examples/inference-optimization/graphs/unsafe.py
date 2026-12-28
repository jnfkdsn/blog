"""Expected capture failure. Run in its own process, without other CUDA work."""
from collect_graphs import save
from probe import environment
import torch

if __name__ == '__main__':
    torch.cuda.set_stream(torch.cuda.Stream())
    x = torch.tensor([7,11],device='cuda')
    assert x.max().item()==11
    torch.cuda.synchronize()
    print(environment())
    g = torch.cuda.CUDAGraph()
    g.capture_begin()
    try:
        x.max().item()
    except RuntimeError as error:
        message = str(error).splitlines()[0]
        print('read',message)
    else:
        raise AssertionError('host read unexpectedly succeeded')
    try:
        g.capture_end()
    except RuntimeError as error:
        end = str(error).splitlines()[0]
        print('end',end)
    else:
        end = 'returned'
    assert 'captur' in message.lower()
    save('unsafe',dict(read=message,end=end))
