// Drives sentry_check with vectors generated from src/weightSentry.py and
// checks the flag against Python's verdict. Only `flag` is compared: detection
// is the quantity every measurement in this project rests on, while the repair
// path's no-candidate fallback is deliberately simplified in the RTL.
//
// Run as: simv +vec=<file>. Parameters are set with -pvalue at compile time.
module tb_sentry_check;
    parameter EXP_W  = 8;
    parameter MANT_W = 23;
    parameter MODE   = 0;
    parameter REPAIR = 0;
    localparam W = EXP_W + MANT_W + 1;

    reg  [W-1:0]     w_in, lo, hi;
    reg  [EXP_W-1:0] emax, emin;
    reg              want;
    wire [W-1:0]     w_out;
    wire             flag;

    sentry_check #(.EXP_W(EXP_W), .MANT_W(MANT_W), .MODE(MODE), .REPAIR(REPAIR)) dut (
        .w_in(w_in), .emax(emax), .emin(emin), .lo(lo), .hi(hi),
        .w_out(w_out), .flag(flag));

    string  path;
    integer fd, n = 0, bad = 0;

    initial begin
        if (!$value$plusargs("vec=%s", path)) $fatal(1, "usage: simv +vec=<vectors>");
        fd = $fopen(path, "r");
        if (fd == 0) $fatal(1, "cannot open %s", path);

        while ($fscanf(fd, "%h %h %h %h %h %d", w_in, emax, emin, lo, hi, want) == 6) begin
            #1;
            n = n + 1;
            if (flag !== want) begin   // !== so an X on flag counts as a mismatch
                if (bad < 5)
                    $display("    MISMATCH w=%h emax=%h emin=%h lo=%h hi=%h  rtl=%b py=%b",
                             w_in, emax, emin, lo, hi, flag, want);
                bad = bad + 1;
            end
        end
        $fclose(fd);

        if (bad != 0 || n == 0) begin
            $display("%7d vectors  %0d mismatches  FAIL", n, bad);
            $finish(0);
        end
        else $display("%7d vectors  %0d mismatches  OK", n, bad);
        $finish(0);   // the Makefile greps for OK: simv exits 0 either way
    end
endmodule
