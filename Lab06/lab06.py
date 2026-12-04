import scipy
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import time
from scipy.signal import butter, cheby1, filtfilt

def Lab06_ex2():
    t = np.linspace(-2, 3, 1000)
    x = np.random.rand(100)
    rectangular = ((t > 0) & (t < 1)).astype(float)

    fig, axs = plt.subplots(4, 2)
    axs[0][0].plot(x)
    axs[0][1].plot(t, rectangular)

    # in baza Teoremei Limita Centrala, media sau suma unui numar de variabile aleatoare tinde sa urmeze o distributie normala
    for i in range(3):
        x = signal.convolve(x, x, mode='same')
        rectangular = signal.convolve(rectangular, rectangular, mode='same')
        axs[i+1][0].plot(x)
        axs[i+1][1].plot(t, rectangular)

    # plt.show()
    plt.savefig("lab06_ex2_rect_rand.pdf", format="pdf")
    plt.close()


def randomPoly(degree, low, high):
    coeffs = np.random.randint(low, high+1, degree+1)

    while coeffs[0] == 0:
        coeffs[0] = np.random.randint(low, high+1)

    return coeffs

def fft_multiplication(p, q):
    result_length = len(p) + len(q) - 1

    P = np.fft.fft(p, result_length)
    Q = np.fft.fft(q, result_length)

    # element-wise multiplication (in frequency domain)
    R = P * Q
    r = np.fft.ifft(R)

    # Remove small numerical errors and recover integer coefficients
    return np.rint(r.real).astype(int)

def Lab06_ex3():
    degreeN = 10000

    poly1 = randomPoly(degreeN, -10, 10)
    poly2 = randomPoly(degreeN, -10, 10)

    t0 = time.time()
    direct_prod = np.convolve(poly1, poly2)
    t1 = time.time() - t0

    t0_FFT = time.time()
    # the fft product will be calculated using the formula: IFFT(FFT(p) . FFT(q)) = p * q
    fft_prod = fft_multiplication(poly1, poly2)
    t1_FFT = time.time() - t0_FFT

    print(f"Direct product duration: {t1}\n FFT multiplication duration: {t1_FFT}")

def eval_at_func(points):
    return np.sin(points)

def Lab06_ex4():    
    n = 20
    points_to_evaluate = np.random.randint(1, 100, 20)

    samples_arr = eval_at_func(points_to_evaluate)

    d = 5
    rotated_arr = np.array(samples_arr)
    rotated_arr = np.append(rotated_arr[d:], rotated_arr[:d])

    # how similar the original and shifted vector are, for each possible shift
    correlation_vals = np.fft.ifft(np.conj(np.fft.fft(samples_arr)) * np.fft.fft(rotated_arr))
    correlation_vals2 = np.fft.ifft(np.fft.fft(rotated_arr) / np.fft.fft(samples_arr))
    recovered_d = np.argmax(np.abs(correlation_vals))
    recovered_d2 = np.argmax(np.abs(correlation_vals2))
    print(recovered_d)
    print(recovered_d2)

def rectangular_window(n):
    return np.ones(n)

def hanning_window(n):
    return np.hanning(n)

def signal_sine(f, fs, N):
    t = np.arange(N)/fs
    return np.sin(2 * np.pi * f * t)

def Lab06_ex5():
    n = 200
    hanning = hanning_window(n)
    rectangular = rectangular_window(n)

    f = 200 
    fs = 20000 
    N = 1600
    t = np.arange(N)/fs
    signal = signal_sine(f, fs, N)
    windowed_signal_rectangular = signal[0 : 200] * rectangular
    windowed_signal_hann = signal[0 : 200] * hanning

    fig, axs = plt.subplots(2)
    axs[0].plot(t[:n], windowed_signal_hann, color='red')
    axs[1].plot(t[:n], windowed_signal_rectangular, color='blue')
    # plt.show()

def moving_average_filter(signal, w):
    return np.convolve(signal, np.ones(w), 'valid') / w

def Lab06_ex6_filter_order_exp(signal, Wn):
    orders = [2, 5, 8]

    fig, axs = plt.subplots(3, figsize=(14, 9), sharey=True)

    for i in range(len(orders)):
        order = orders[i]

        b1, a1 = butter(order, Wn, btype='low')
        b2, a2 = cheby1(order, 5, Wn, btype='low')

        filtered_butter = filtfilt(b1, a1, signal)
        filtered_cheby = filtfilt(b2, a2, signal)

        axs[i].plot(signal, alpha=0.3, label="Raw")
        axs[i].plot(filtered_butter, label="Butterworth")
        axs[i].plot(filtered_cheby, label="Chebyshev")

        axs[i].set_title(f"Order = {order}")
        axs[i].legend()
    
    plt.savefig("lab06_ex6_order_exp.pdf")
    plt.close()

def Lab06_ex6_cheby_ripple_exp(signal, Wn):
    rps = [0.5, 1, 3, 5, 10]

    fig, axs = plt.subplots(len(rps), figsize=(14, 12),
                            sharey=True)

    for i in range(len(rps)):
        b, a = cheby1(5, rps[i], Wn, btype='low')

        filtered = filtfilt(b, a, signal)

        axs[i].plot(signal, alpha=0.3, label="Raw")
        axs[i].plot(filtered, label="Chebyshev")

        axs[i].set_title(f"rp = {rps[i]} dB")
        axs[i].legend()

    plt.savefig("lab06_ex6_ripple_exp.pdf", format="pdf")
    plt.close()

def Lab06_ex6():
    x = np.genfromtxt('Train.csv', delimiter=',', usecols=[2])
    x = x[np.isfinite(x)]

    # (a)
    # datele sunt esantionate din ora in ora deci 3 zile ar insemna 72h
    three_days = x[:72]

    # (b)
    f = 200 
    fs = 20000 
    N = 1600
    t = np.arange(N)/fs
    signal = signal_sine(f, fs, N)

    w = [5, 9, 13, 17]
    # fig, axs = plt.subplots(4)
    for i in range(len(w)):
        sine = moving_average_filter(signal, w[i])
        offset = w[i]//2

        # axs[i].plot(t[offset:offset+len(sine)], sine)
        # axs[i].set_title(f"Window size = {w[i]}")
    
    # plt.show()

    #(c)
    fs = 1 / 3600
    fc = 1 / (6 * 3600)

    nyquist = fs / 2
    Wn = fc / nyquist

    print("Cutoff frequency (Hz):", fc)
    print("Normalized frequency:", Wn)

    #(d)
    order = 5
    rp = 5

    b_butter, a_butter = butter(order, Wn, btype='low')
    b_cheby, a_cheby = cheby1(order, rp, Wn, btype='low')

    # (e)
    filtered_butter = filtfilt(b_butter, a_butter, x)
    filtered_cheby = filtfilt(b_cheby, a_cheby, x)
    # plt.figure(figsize=(14, 5))

    # plt.plot(signal, label="Raw traffic", alpha=0.4)
    # plt.plot(filtered_butter, label="Butterworth")
    # plt.plot(filtered_cheby, label="Chebyshev")

    # plt.xlabel("Sample index")
    # plt.ylabel("Traffic volume")
    # plt.legend()
    # plt.show()
    # Lab06_ex6_filter_order_exp(x, Wn)
    Lab06_ex6_cheby_ripple_exp(x, Wn)

Lab06_ex6()

def sinc_signal(t, B):
    return np.sinc(B * t)**2

def reconstruct_signal(t, t_samples, samples, Ts):
    reconstructed = np.zeros(len(t))

    for i in range(len(samples)):
        reconstructed += samples[i] * np.sinc(
            (t - t_samples[i]) / Ts
        )

    return reconstructed

def Lab06_ex1():
    B = 2
    t = np.linspace(-3, 3, 1000)
    signal = sinc_signal(t, B)

    frequencies = [1, 1.5, 2, 4]

    fig, axs = plt.subplots(2, 2, figsize=(12, 8))
    axs = axs.flatten()

    for i in range(len(frequencies)):
        fs = frequencies[i]
        Ts = 1 / fs

        # Sample the signal
        n = np.arange(-int(3 / Ts), int(3 / Ts) + 1)
        t_samples = n * Ts
        samples = sinc_signal(t_samples, B)

        # Reconstruct the signal
        reconstructed = reconstruct_signal(
            t, t_samples, samples, Ts
        )

        # Plot the signals
        axs[i].plot(t, signal, label="Original")
        axs[i].plot(t, reconstructed, "--",
                    label="Reconstructed")
        axs[i].stem(t_samples, samples, label="Samples")

        axs[i].set_title(f"fs = {fs} Hz")
        axs[i].legend()
        axs[i].grid()

    plt.tight_layout()
    plt.savefig("Lab06_ex1_B_2.pdf", format="pdf")
    plt.close()

Lab06_ex1()
