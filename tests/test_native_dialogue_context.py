import itertools,unittest,math
from types import SimpleNamespace
import torch
from yunlu_nodes.native_speaker_windows import PPCNativeSpeakerCapture, VoiceWindow
from yunlu_nodes.native_speaker_windows.speaker_attention import build_speaker_attention

class SeparateTurns(unittest.TestCase):
    def check_rows(self, roles, first, count, weights, pause):
        # Independent token-by-token oracle for each query and source.
        owners = ["AB"[(first+j)%2] for j in range(count)]
        wins, speech = [], []
        for i, tag in enumerate(owners):
            n = 2+i%3
            wins.append(VoiceWindow(len(speech), len(speech)+n, tag))
            speech.extend([tag]*n)
            if pause:
                wins.append(VoiceWindow(len(speech), len(speech)+1, None))
                speech.append(None)
        lo = 3+3*len(roles)
        hi = lo+len(speech)*2
        segments = ((0,3,"text"), *((3+3*j,6+3*j,"ref_audio")for j in range(len(roles))),
                    (lo,hi,"audio"), (hi,hi+5,"video"))
        n = hi+5
        layout = SimpleNamespace(signature=(1,1,1,1,len(speech)),seq_len=n,segments=segments)
        route = build_speaker_attention(layout,wins,roles,separate_turns=True,
                                         owner_reads_only=bool(roles),voice_weights=weights)
        who = [None]*lo + speech*2 + [None]*5
        ref = [None]*3+[x for role in roles for x in [role]*3]+[None]*(n-lo)
        matrix = torch.zeros(n,n,dtype=torch.float64)
        for span in route.ranges:
            for a,b in route.allowed[span.scope]:
                matrix[span.start:span.stop,a:b] += 1
        def multiplicity(i,j):
            if ref[i]:
                return int(ref[i]==ref[j])
            if ref[j]:
                return weights[roles.index(ref[j])] if who[i]==ref[j] else 0
            return int(not who[i] or not who[j] or who[i]==who[j])
        expected = torch.tensor([[multiplicity(i,j)for j in range(n)]for i in range(n)])
        self.assertTrue(torch.equal(matrix,expected))
        if count==4 and pause:
            x,y,z = [torch.randn(1,3,n,8,dtype=torch.float64)for _ in range(3)]
            actual = route(None,x,y,z,3,skip_reshape=True)
            logits = (x@y.transpose(-1,-2))/math.sqrt(8)+matrix.log()
            pred = (logits.softmax(-1)@z).transpose(1,2).flatten(2)
            torch.testing.assert_close(actual,pred,atol=1e-11,rtol=1e-11)

    def test_both_channels(self):
        for slots in [(),("A",),("B",),("A","B"),("B","A")]:
            for first,count,pause in itertools.product(range(2),range(2,7),[False,True]):
                for weights in itertools.product((1,2,4),repeat=len(slots)):
                    self.check_rows(slots,first,count,weights+(1,)*(2-len(slots)),pause)

    def test_refuse_invalid(self):
        prompt = ("A alone speaks without a voice reference from 0:00.00, finishes by 0:01.00: <d>One</d>\n"
                  "B alone speaks without a voice reference from 0:01.00, finishes by 0:02.00: <d>Two</d>")
        capture = PPCNativeSpeakerCapture()
        for wrong in [dict(dialogue_context="other"),dict(dialogue_context="same_speaker"),
                      dict(single_reference_role="A"),dict(voice_weight_1=2),dict(voice_weight_2=2),
                      dict(seal_references=True),dict(owner_reads_only=True)]:
            args = dict(dialogue_context="same_speaker_no_refs")
            args.update(wrong)
            with self.assertRaises(ValueError):
                capture.capture(None,prompt,**args)
        for broken in [prompt.replace("without a voice reference","with <Audio 1>"),
                       prompt.replace("from 0:01","from 0:00"),"",prompt+"<d>other</d>"]:
            with self.assertRaises(ValueError):
                capture.capture(None,broken,dialogue_context="same_speaker_no_refs")

    def test_packed_kernel_matches_dense(self):
        windows = [VoiceWindow(0, 2, "A"), VoiceWindow(2, 3, None), VoiceWindow(3, 7, "B")]
        layout = SimpleNamespace(signature=(1,1,1,1,7),seq_len=29,segments=(
            (0,2,"text"),(2,5,"ref_audio"),(5,8,"ref_audio"),(8,22,"audio"),(22,29,"video")))
        route = build_speaker_attention(layout,windows,("A","B"),separate_turns=True,
                                        owner_reads_only=True,voice_weights=(4,2))
        def kernel(qkv, dtype):
            q,k,v = qkv
            qkv.clear()
            self.assertTrue(all(x.is_contiguous() for x in (q,k,v)))
            result = torch.nn.functional.scaled_dot_product_attention(*(x.transpose(1,2) for x in (q,k,v)))
            k.zero_()
            return result.transpose(1,2)
        for heads in (1,4,9):
            data = [torch.randn(2,heads,29,8,dtype=torch.float64).transpose(1,2) for _ in range(3)]
            saved = [x.clone() for x in data]
            expected = route(None, *(x.transpose(1,2) for x in data), heads, skip_reshape=True)
            actual = route._packed_sage(kernel,data.copy(),torch.float64)
            torch.testing.assert_close(actual.flatten(2), expected, atol=1e-11,rtol=1e-11)
            self.assertTrue(all(torch.equal(x,y) for x,y in zip(saved,data)))

    def test_shared_query_neighborhoods(self):
        # Cover a full tile removed, a partial tile on each edge, a short
        # utterance, and a pause split across neighboring tiles.
        for roles in [(), ("A",), ("B",)]:
            for prefix in (1, 32, 63, 64, 127, 128, 193):
                for gap in (0, 1, 16, 129):
                    windows = [VoiceWindow(0,300,"B")]
                    if gap:
                        windows.append(VoiceWindow(300,300+gap,None))
                    size = 680+gap
                    windows.extend([VoiceWindow(300+gap,679+gap,"A"),VoiceWindow(679+gap,size,"B")])
                    a = prefix + 15*len(roles)
                    b = a + size*2
                    segments = [(0,prefix,"text")]
                    if roles:
                        segments.append((prefix,a,"ref_audio"))
                    segments.extend([(a,b,"audio"),(b,b+300,"video")])
                    layout = SimpleNamespace(signature=(1,1,1,1,size),seq_len=b+300,segments=segments)
                    new = build_speaker_attention(layout,windows,roles,owner_reads_only=bool(roles),
                                                  separate_turns=True)
                    shared = ((prefix,a),) if roles else ()
                    parts, offsets = new.shared_gather[shared]
                    actual = [i for l,h in parts for i in range(l,h)]
                    if roles:
                        old = build_speaker_attention(layout,windows,roles,owner_reads_only=True)
                        before = [i for s in old.queries[shared] for i in range(s.start,s.stop)]
                    else:
                        before = list(range(layout.seq_len))
                    index = {v:i for i,v in enumerate(before)}
                    for item,offset in zip(new.queries[shared],offsets):
                        start = index[item.start]
                        self.assertEqual(actual[offset:offset+item.stop-item.start],
                                         list(range(item.start,item.stop)))
                        for n in (64,128):
                            for u in range(0,item.stop-item.start):
                                i,j = (offset+u)//n*n,(start+u)//n*n
                                self.assertEqual(actual[i:i+n],before[j:j+n])

    def test_private_row_buffers(self):
        from yunlu_nodes.native_speaker_windows.speaker_attention import _gather_rows
        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda")
        for device in devices:
            for width in (8, 64, 128):
                for layout in ("dense", "transpose", "strided"):
                    data = torch.randn(2, 51, 13, width, device=device)
                    if layout == "transpose":
                        data = data.transpose(1, 2).contiguous().transpose(1, 2)
                    if layout == "strided":
                        data = data[:, ::2]
                    original = data.clone()
                    for tile in (slice(0, 8), slice(8, 16), slice(0, 13)):
                        for spans in ([(0, 26)], [(0, 5), (9, 15), (2, 6), (2, 6)]):
                            actual = _gather_rows(data, spans, tile)
                            expected = torch.cat([data[:, l:h, tile] for l, h in spans], dim=1)
                            self.assertTrue(actual.is_contiguous())
                            self.assertTrue(torch.equal(actual, expected))
                            actual.zero_()
                            self.assertTrue(torch.equal(data, original))
