; Twisted star: one line from the floor to the rim, no seam
;PRINT material=PLA nozzle=0.4
#<r>=30         ; middle radius
#<deep>=4       ; how far the points stand out
#<points>=5
#<tall>=80
#<twist>=90     ; degrees from foot to rim
#<h>=0.2        ; layer
#<w>=0.5        ; width of the strand
#<step>=3       ; degrees a move

; ---- the floor: three layers of a spiral, out, in and out again
M106 S0
#<rings>=ROUND[#<r>/#<w>]
#<k>=1
WHILE [#<k> LE 3] DO1
  ;LAYER
  #<i>=6
  WHILE [#<i> LE #<rings>*360/#<step>] DO2
    #<a>=#<i>*#<step>
    #<s>=#<a>/360/#<rings>                                ; 0 in the middle, 1 at the edge
    IF [#<k> EQ 2] THEN #<a>=[#<rings>*360]-#<a>+18, #<s>=1-#<s>+[6*#<step>/360/#<rings>]
    #<edge>=#<r>+#<deep>*COS[#<points>*#<a>]
    #<lean>=#<deep>*#<points>*SIN[#<points>*#<a>]         ; rings lie closer where the outline runs askew
    #<pitch>=#<edge>/#<rings>*#<edge>/SQRT[#<edge>*#<edge>+#<lean>*#<lean>]
    BEAD W[MAX[#<pitch>,0.3]] H[#<h>]
    IF [#<i> EQ 6] THEN
      G0 X[128+#<edge>*#<s>*COS[#<a>]] Y[128+#<edge>*#<s>*SIN[#<a>]] F15000
      G0 Z[#<k>*#<h>] F1200
    ELSE
      G1 X[128+#<edge>*#<s>*COS[#<a>]] Y[128+#<edge>*#<s>*SIN[#<a>]] E[BEAD] F2400
    ENDIF
    #<i>=#<i>+1
  END2
  M106 S255                                               ; fan on after the first layer
  #<k>=#<k>+1
END1

; ---- the wall: climbs one layer a turn, all the way
#<z0>=3*#<h>
#<turns>=ROUND[[#<tall>-#<z0>]/#<h>]
#<t>=0
WHILE [#<t> LT #<turns>] DO1
  ;LAYER
  #<i>=1
  WHILE [#<i> LE 360/#<step>] DO2
    #<n>=#<t>+#<i>*#<step>/360                            ; turns so far
    #<z>=#<z0>+#<h>*#<n>
    #<a>=360*#<n>
    #<rr>=#<r>+#<deep>*COS[#<points>*[#<a>-#<twist>*[#<z>-#<z0>]/#<tall>]]
    BEAD W[#<w>] H[MIN[#<h>,0.05+#<h>*#<n>]]              ; the first turn starts thin
    G1 X[128+#<rr>*COS[#<a>]] Y[128+#<rr>*SIN[#<a>]] Z[#<z>] E[BEAD] F2400
    #<i>=#<i>+1
  END2
  #<t>=#<t>+1
END1
G1 E-0.8 F1800
G0 Z[#<tall>+5] F1200
