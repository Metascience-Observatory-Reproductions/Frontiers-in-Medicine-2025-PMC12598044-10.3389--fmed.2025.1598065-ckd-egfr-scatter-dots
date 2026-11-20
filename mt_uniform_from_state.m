function u = mt_uniform_from_state(n, state_file)
% n draws of MATLAB's rand after rng(seed): 53-bit doubles from pairs of 32-bit Mersenne Twister
% words, (a >> 5) * 2^26 + (b >> 6), divided by 2^53; the state is read from state_file
% (624 words, then a position line). Only used under GNU Octave; MATLAB calls its own rand.
  st = load(state_file);
  mt = uint64(st(1:624));
  words = mt_words(mt, 2 * n);
  u = (floor(words(1:2:end) / 32) * 67108864 + floor(words(2:2:end) / 64)) / 9007199254740992;
  u = u(:);
end

function out = mt_words(mt, nwords)
% tempered 32-bit outputs of MT19937 starting from the state mt (uint64 holding 32-bit words)
  N = 624; Mo = 397; MASK = uint64(4294967295);
  out = zeros(nwords, 1);
  got = 0;
  while got < nwords
    for i = 1:N
      i1 = mod(i, N) + 1; im = mod(i + Mo - 1, N) + 1;
      y = bitor(bitand(mt(i), uint64(2147483648)), bitand(mt(i1), uint64(2147483647)));
      nxt = bitxor(mt(im), bitshift(y, -1));
      if bitand(y, uint64(1)), nxt = bitxor(nxt, uint64(2567483615)); end
      mt(i) = nxt;
    end
    for i = 1:N
      y = mt(i);
      y = bitxor(y, bitshift(y, -11));
      y = bitxor(y, bitand(bitand(bitshift(y, 7), MASK), uint64(2636928640)));
      y = bitxor(y, bitand(bitand(bitshift(y, 15), MASK), uint64(4022730752)));
      y = bitxor(y, bitshift(y, -18));
      got = got + 1;
      if got > nwords, break; end
      out(got) = double(y);
    end
  end
end
