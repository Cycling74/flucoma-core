/*
Part of the Fluid Corpus Manipulation Project (http://www.flucoma.org/)
Copyright University of Huddersfield.
Licensed under the BSD-3 License.
See license.md file in the project root for full license information.
This project has received funding from the European Research Council (ERC)
under the European Union’s Horizon 2020 research and innovation programme
(grant agreement No 725899).
*/

#pragma once

#include "WindowFuncs.hpp"
#include "../util/AlgorithmUtils.hpp"
#include "../util/FFT.hpp"
#include "../util/FluidEigenMappings.hpp"
#include "../util/PartialTracking.hpp"
#include "../util/PeakDetection.hpp"
#include "../../data/FluidIndex.hpp"
#include "../../data/FluidMemory.hpp"
#include "../../data/TensorTypes.hpp"
#include <Eigen/Core>
#include <cmath>
#include <queue>

namespace fluid {
namespace algorithm {


class SineExtraction
{
  using ArrayXd = Eigen::ArrayXd;
  using VectorXd = Eigen::VectorXd;
  using ArrayXcd = Eigen::ArrayXcd;
  template <typename T>
  using vector = rt::vector<T>;

public:
  /* Everything that outlives a call is allocated here from `persistent`, sized
     for fft sizes up to maxFFT, minimum track lengths up to maxMinTrackLength
     and at most maxPeaks (default maxFFT / 4, the most a frame can hold) peaks
     per frame; the allocator given to processFrame serves temporaries only. */
  SineExtraction(index maxFFT, index maxMinTrackLength, Allocator& persistent,
                 index maxPeaks = 0)
      : mMaxPeaks(maxPeaks > 0 ? maxPeaks : maxFFT / 4),
        mTracking(mMaxPeaks, maxMinTrackLength, persistent),
        mRingFrames(maxMinTrackLength + 1),
        mRing(asUnsigned(mRingFrames * (maxFFT / 2 + 1)), persistent),
        mWindowTransform(maxFFT, persistent)
  {}

  /* A frame is the bins of the FFT; the most that can wait is maxMinTrackLength
     + 1. Not for use on the audio thread: computing the window transform
     builds an FFT. */
  void init(index windowSize, index fftSize, index transformSize,
            Allocator& persistent)
  {
    mBins = fftSize / 2 + 1;
    mCurrentFrame = 0;
    mCount = 0;
    mHead = 0;
    mScale = 1.0 / (windowSize / 4.0); // scale to original amplitude
    computeWindowTransform(windowSize, transformSize, persistent);
    mTracking.init();
    mWindowBinIncr = mWindowTransform.size() / (mBins - 1) / 2;
    mInvWindowBinIncr = 1.0 / mWindowBinIncr;
    mInitialized = true;
  }

  void processFrame(const ComplexVectorView in, ComplexMatrixView out,
                    double sampleRate, double detectionThreshold,
                    index minTrackLength, double birthLowThreshold,
                    double birthHighThreshold, index trackMethod, double zetaA,
                    double zetaF, double delta, index bandwidth,
                    Allocator& alloc)
  {
    assert(mInitialized);
    using namespace Eigen;
    index                    fftSize = 2 * (mBins - 1);
    minTrackLength = std::min(std::max<index>(minTrackLength, 1),
                              mTracking.maxMinTrackLength());

    if (minTrackLength != mTracking.minTrackLength()) { mCount = 0; }

    Eigen::Map<ArrayXcd> frame(slot((mHead + mCount) % mRingFrames), mBins);
    frame = _impl::asEigen<Array>(in);
    mCount++;
    ScopedEigenMap<ArrayXd> mag(in.size(), alloc);
    mag = frame.abs().real();
    mag = mag * mScale;
    ScopedEigenMap<ArrayXd> logMag(in.size(), alloc);
    logMag = 20 * mag.max(epsilon).log10();

    vector<SinePeak> peaks(0, alloc);
    peaks.reserve(asUnsigned(mMaxPeaks));
    auto tmpPeaks =
        mPeakDetection.process(logMag, 0, -infinity, true, false, alloc);
    for (auto p : tmpPeaks)
    {
      if (p.second > detectionThreshold)
      {
        if (asSigned(peaks.size()) >= mMaxPeaks)
        {
          mPeaksDropped++;
          continue;
        }
        double hz = sampleRate * p.first / fftSize;
        peaks.push_back({hz, p.second, false});
      }
    }

    double maxAmp = 20 * std::log10(mag.maxCoeff());
    mTracking.processFrame(peaks, maxAmp, minTrackLength, birthLowThreshold,
                           birthHighThreshold, trackMethod, zetaA, zetaF, delta,
                           alloc);
    vector<SinePeak> sinePeaks(0, alloc);
    sinePeaks.reserve(asUnsigned(mMaxPeaks));
    mTracking.getActivePeaks(sinePeaks);
    ScopedEigenMap<ArrayXd> frameSines(mBins, alloc);
    frameSines.setZero();
    for (auto& p : sinePeaks)
    {
      synthesizePeak(frameSines, p, sampleRate, bandwidth);
    }
    ScopedEigenMap<ArrayXXcd> result(mBins, 2, alloc);
    if (mCount <= mTracking.minTrackLength())
    {
      result.col(0).setZero();
      result.col(1).setZero();
    }
    else
    {
      Eigen::Map<ArrayXcd>    resultFrame(slot(mHead), mBins);
      ScopedEigenMap<ArrayXd> resultMag(resultFrame.size(), alloc);
      resultMag = resultFrame.abs().real();
      for (index i = 0; i < mBins; i++)
      {
        if (frameSines(i) >= resultMag(i))
        {
          result(i, 0) = resultFrame(i);
          result(i, 1) = 0;
        }
        else
        {
          double sineWeight = frameSines(i) / resultMag(i);
          result(i, 0) = resultFrame(i) * sineWeight;
          result(i, 1) = resultFrame(i) * (1 - sineWeight);
        }
      }
      mHead = (mHead + 1) % mRingFrames; // pop
      mCount--;
    }
    mTracking.prune();
    _impl::asEigen<Array>(out) = result;
    mCurrentFrame++;
  }

  void reset() { mCurrentFrame = 0; }

  bool initialized() const { return mInitialized; }

  const PartialTracking& tracking() const { return mTracking; }
  index                  peaksDropped() const { return mPeaksDropped; }

private:
  std::complex<double>* slot(index i) { return mRing.data() + i * mBins; }

  void computeWindowTransform(index windowSize, index transformSize,
                              Allocator& alloc)
  {
    index halfBW = transformSize / 2;
    mWindowTransform.head(transformSize) = ArrayXd::Zero(transformSize);
    ScopedEigenMap<ArrayXd> window(ArrayXd::Zero(windowSize), alloc);
    FFT                     fft(transformSize, alloc);
    WindowFuncs::map()[WindowFuncs::WindowTypes::kHann](windowSize, window);
    ScopedEigenMap<ArrayXcd> transform(transformSize / 2 + 1, alloc);
    transform = fft.process(Eigen::Map<ArrayXd>(window.data(), windowSize));
    for (index i = 0; i < halfBW; i++)
    {
      mWindowTransform(halfBW + i) = mWindowTransform(halfBW - i) =
          std::abs(transform(i));
    }
  }

  double interpolateWindow(double pos)
  {
    index  floor = std::lrint(std::floor(pos));
    double frac = pos - floor;
    double dY = mWindowTransform(floor + 1) - mWindowTransform(floor);
    return mWindowTransform(floor) + frac * mInvWindowBinIncr * dY;
  }

  /* Adds the peak's window transform to `sine`. Each bin is written by at
     most one of the two loops, so adding the value in place is the same sum as
     adding a separate array that is zero elsewhere (the product is a statement
     of its own so that it is rounded before the add, as it was when stored). */
  void synthesizePeak(ScopedEigenMap<ArrayXd>& sine, SinePeak p,
                      double sampleRate, index bandwidth)
  {
    using namespace std;
    index  halfBW = bandwidth / 2;
    double freqBin = p.freq * 2 * (mBins - 1) / sampleRate;
    if (freqBin >= mBins - 1) freqBin = mBins - 1;
    if (freqBin < 0) freqBin = 0;
    index  freqBinFloor = lrint(floor(freqBin));
    index  freqBinCeil = freqBinFloor + 1;
    double amp = 0.5 * pow(10, p.logMag / 20);
    double pos = mWindowTransform.size() / 2 +
                 ((freqBinCeil - freqBin) * mWindowBinIncr);
    for (index i = freqBinCeil; pos < mWindowTransform.size() - 2 &&
                                i < min(freqBinCeil + halfBW, mBins - 1);
         i++, pos += mWindowBinIncr)
    {
      const double v = amp * interpolateWindow(pos); // its own statement: not fused into the add
      sine[i] += v;
    }
    pos = (mWindowTransform.size() / 2) -
          ((freqBin - freqBinFloor) * mWindowBinIncr);
    for (index i = freqBinFloor;
         pos > 1 && i > max(freqBinFloor - halfBW, asSigned(0));
         i--, pos -= mWindowBinIncr)
    {
      const double v = amp * interpolateWindow(pos); // its own statement: not fused into the add
      sine[i] += v;
    }
  }

  PeakDetection           mPeakDetection;
  index                   mMaxPeaks;
  PartialTracking         mTracking;
  index                   mBins{513};
  index                   mCurrentFrame{0};
  index                   mRingFrames;
  vector<std::complex<double>> mRing; // the frames waiting for their tracks
  index                   mHead{0};
  index                   mCount{0};
  ScopedEigenMap<ArrayXd> mWindowTransform;
  double                  mScale{1.0};
  bool                    mInitialized{false};
  double                  mWindowBinIncr;
  double                  mInvWindowBinIncr;
  index                   mPeaksDropped{0};
};
} // namespace algorithm
} // namespace fluid
