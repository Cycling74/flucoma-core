/*
Part of the Fluid Corpus Manipulation Project (http://www.flucoma.org/)
Copyright University of Huddersfield.
Licensed under the BSD-3 License.
See license.md file in the project root for full license information.
This project has received funding from the European Research Council (ERC)
under the European Union’s Horizon 2020 research and innovation programme
(grant agreement No 725899).
*/

/* Optionally using linear programming method from
Neri, J., and Depalle, P., "Fast Partial Tracking of Audio with Real-Time
Capability through Linear Programming". Proceedings of DAFx-2018.
*/

#pragma once

#include "Munkres.hpp"
#include "../../data/FluidIndex.hpp"
#include "../../data/FluidMemory.hpp"
#include <Eigen/Core>
#include <cmath>
#include <cstdint>
#include <queue>

namespace fluid {
namespace algorithm {

struct SinePeak
{
  double freq;
  double logMag;
  bool   assigned;
};

/* Frame numbers, track ids and a track's peak count grow for as long as the
   tracker runs, so they are 64 bits wide wherever `index` is not. */
using TrackCount = std::int64_t;

/* A track's header. Its peaks are the last `history` frames of the track, kept
   in a ring of the tracker's slot storage (see PartialTracking). */
struct SineTrack
{
  TrackCount startFrame;
  TrackCount endFrame;
  bool       active;
  bool       assigned;
  TrackCount trackId;
  index      slot;  // the ring this track owns
  TrackCount count; // peaks pushed so far; peak j of the track is entry j %
                    // history
};

/* Every container is sized when the tracker is constructed, from the largest
   number of peaks one frame can hold (maxPeaks) and the largest minimum track
   length (maxMinTrackLength), and nothing grows afterwards. The persistent
   allocator owns the state that outlives a call; the allocator passed to a call
   serves only temporaries that die with it. */
class PartialTracking
{
  using ArrayXd = Eigen::ArrayXd;
  template <typename T>
  using vector = rt::vector<T>;

public:
  /* Tracks that can exist at once, and so ring slots: at most maxPeaks are
     active (each holds a distinct peak of the latest frame), and at most
     2 * maxPeaks dead tracks at least minTrackLength frames long wait in the
     latency window to be read (each was alive for minTrackLength frames before
     dying inside a window of minTrackLength frames, and no frame holds more
     than maxPeaks live tracks). Dead tracks shorter than minTrackLength are
     never read and are dropped as they die. */
  static index trackCapacity(index maxPeaks) { return 3 * maxPeaks + 3; }

  PartialTracking(index maxPeaks, index maxMinTrackLength, Allocator& persistent)
      : mMaxPeaks(maxPeaks), mHistory(maxMinTrackLength + 1),
        mCapacity(trackCapacity(maxPeaks)),
        mTracks(asUnsigned(mCapacity), persistent),
        mRing(asUnsigned(mCapacity * mHistory), persistent),
        mFreeSlots(asUnsigned(mCapacity), persistent),
        mPrevPeaks(asUnsigned(maxPeaks), persistent),
        mPrevTracks(asUnsigned(maxPeaks), persistent)
  {}

  void init()
  {
    using namespace std;

    mCurrentFrame = 0;
    mNumTracks = 0;
    mNumPrev = 0;
    mNumFree = mCapacity;
    for (index i = 0; i < mCapacity; i++)
      mFreeSlots[asUnsigned(i)] = mCapacity - 1 - i;
    mZetaA = 0;
    mZetaF = 0;
    mDelta = 0;
    mPrevMaxAmp = 0;
    mLastTrackId = 1;
    mInitialized = true;
  }

  index minTrackLength() { return mMinTrackLength; }
  index maxMinTrackLength() const { return mHistory - 1; }
  index maxPeaks() const { return mMaxPeaks; }

  /* Counters of what a capacity limit did (see the header comments). */
  index evictions() const { return mEvictions; }
  index droppedBirths() const { return mDroppedBirths; }
  index highWaterTracks() const { return mHighWaterTracks; }
  TrackCount trackIdsIssued() const { return mLastTrackId - 1; }
  index historyMisses() const { return mHistoryMisses; }

  void processFrame(vector<SinePeak>& peaks, double maxAmp,
                    index minTrackLength, double birthLowThreshold,
                    double birthHighThreshold, index method, double zetaA,
                    double zetaF, double delta, Allocator& alloc)
  {
    assert(mInitialized);
    mMinTrackLength = minTrackLength;
    mBirthLowThreshold = birthLowThreshold;
    mBirthHighThreshold = birthHighThreshold;
    mBirthRange = mBirthLowThreshold - mBirthHighThreshold;
    if (zetaA != mZetaA || zetaF != mZetaF || delta != mDelta)
    {
      mZetaA = zetaA;
      mZetaF = zetaF;
      mDelta = delta;
      updateVariances();
    }
    if (method == 0)
      assignGreedy(peaks, maxAmp, alloc);
    else
      assignMunkres(peaks, maxAmp, alloc);
    dropShortDead();
    mHighWaterTracks = std::max(mHighWaterTracks, mNumTracks);
    mCurrentFrame++;
  }

  void prune()
  {
    index kept = 0;
    for (index i = 0; i < mNumTracks; i++)
    {
      SineTrack& track = mTracks[asUnsigned(i)];
      if (track.endFrame >= 0 &&
          track.endFrame <= mCurrentFrame - mMinTrackLength)
        release(track);
      else
        mTracks[asUnsigned(kept++)] = track;
    }
    mNumTracks = kept;
  }

  /* `sinePeaks` is cleared and filled; reserve it to maxPeaks beforehand. At
     most one peak per track is read, and the peaks read belong to one frame,
     so there are at most maxPeaks of them. */
  void getActivePeaks(vector<SinePeak>& sinePeaks)
  {
    sinePeaks.clear();
    TrackCount latencyFrame = mCurrentFrame - mMinTrackLength;
    if (latencyFrame < 0) return;
    for (index i = 0; i < mNumTracks; i++)
    {
      const SineTrack& track = mTracks[asUnsigned(i)];
      if (track.startFrame > latencyFrame) continue;
      if (track.endFrame >= 0 && track.endFrame <= latencyFrame) continue;
      if (track.endFrame >= 0 &&
          track.endFrame - track.startFrame < mMinTrackLength)
        continue;
      TrackCount j = latencyFrame - track.startFrame;
      // The track keeps its last mHistory peaks: j is in range unless the
      // minimum track length grew past the ring (it is clamped by the caller).
      if (j < track.count - mHistory || j >= track.count)
      {
        mHistoryMisses++;
        continue;
      }
      sinePeaks.push_back(peakAt(track, j));
    }
  }

private:
  SinePeak& peakAt(const SineTrack& track, TrackCount j)
  {
    return mRing[asUnsigned(track.slot * mHistory +
                            static_cast<index>(j % mHistory))];
  }

  void push(SineTrack& track, const SinePeak& peak)
  {
    peakAt(track, track.count) = peak;
    track.count++;
  }

  void release(SineTrack& track)
  {
    mFreeSlots[asUnsigned(mNumFree++)] = track.slot;
  }

  /* A new track: a header in order at the end of the list and a free ring. When
     the capacity (see trackCapacity) is reached, which valid input at a
     constant minTrackLength cannot do, the dead track waiting longest is
     dropped to make room; with none dead the birth is dropped. */
  SineTrack* newTrack(TrackCount startFrame, TrackCount id)
  {
    if (mNumFree == 0 || mNumTracks == mCapacity)
    {
      index victim = -1;
      for (index i = 0; i < mNumTracks; i++)
      {
        const SineTrack& t = mTracks[asUnsigned(i)];
        if (!t.active && t.endFrame >= 0 &&
            (victim < 0 || t.endFrame < mTracks[asUnsigned(victim)].endFrame))
          victim = i;
      }
      if (victim < 0)
      {
        mDroppedBirths++;
        return nullptr;
      }
      release(mTracks[asUnsigned(victim)]);
      for (index i = victim + 1; i < mNumTracks; i++)
        mTracks[asUnsigned(i - 1)] = mTracks[asUnsigned(i)];
      mNumTracks--;
      mEvictions++;
    }
    SineTrack& t = mTracks[asUnsigned(mNumTracks++)];
    t.startFrame = startFrame;
    t.endFrame = -1;
    t.active = true;
    t.assigned = true;
    t.trackId = id;
    t.slot = mFreeSlots[asUnsigned(--mNumFree)];
    t.count = 0;
    return &t;
  }

  /* Tracks that died before they were minTrackLength frames long are never
     read, and nothing else looks at a dead track: drop them as they die. */
  void dropShortDead()
  {
    index kept = 0;
    for (index i = 0; i < mNumTracks; i++)
    {
      SineTrack& track = mTracks[asUnsigned(i)];
      if (!track.active && track.endFrame >= 0 &&
          track.endFrame - track.startFrame < mMinTrackLength)
        release(track);
      else
        mTracks[asUnsigned(kept++)] = track;
    }
    mNumTracks = kept;
  }

  void updateVariances()
  {
    using namespace std;
    mVarA = -pow(mZetaA, 2) * log((mDelta - 1) / (mDelta - 2));
    mVarF = -pow(mZetaF, 2) * log((mDelta - 1) / (mDelta - 2));
  }

  void assignMunkres(vector<SinePeak>& sinePeaks, double maxAmp,
                     Allocator& alloc)
  {
    using namespace Eigen;
    using namespace std;

    typedef Array<int, Dynamic, Dynamic> ArrayXXb;
    for (index k = 0; k < mNumTracks; k++)
      mTracks[asUnsigned(k)].assigned = false;

    if (mNumPrev == 0)
    {
      for (size_t k = 0; k < sinePeaks.size(); k++) mPrevPeaks[k] = sinePeaks[k];
      for (size_t k = 0; k < sinePeaks.size(); k++) mPrevTracks[k] = 0;
      mNumPrev = asSigned(sinePeaks.size());
      return;
    }

    index                   N = mNumPrev;
    index                   M = asSigned(sinePeaks.size());
    ScopedEigenMap<ArrayXd> peakFreqs(M, alloc);
    ScopedEigenMap<ArrayXd> peakAmps(M, alloc);
    ScopedEigenMap<ArrayXd> prevFreqs(N, alloc);
    ScopedEigenMap<ArrayXd> prevAmps(N, alloc);
    vector<TrackCount>      trackAssignment(asUnsigned(M), -1, alloc);
    if (sinePeaks.size() > 0)
    {
      for (index i = 0; i < M; i++)
      {
        peakFreqs(i) = sinePeaks[asUnsigned(i)].freq;
        peakAmps(i) = sinePeaks[asUnsigned(i)].logMag;
      }
      for (index i = 0; i < N; i++)
      {
        prevFreqs(i) = mPrevPeaks[asUnsigned(i)].freq;
        prevAmps(i) = mPrevPeaks[asUnsigned(i)].logMag;
      }
      ScopedEigenMap<ArrayXXd> deltaF(N, M, alloc);
      deltaF.setZero();
      deltaF.colwise() = prevFreqs;
      for (index i = 0; i < N; i++) { deltaF.row(i) -= peakFreqs; }
      ScopedEigenMap<ArrayXXd> deltaA(N, M, alloc);
      deltaA.setZero();
      deltaA.colwise() = prevAmps;
      for (index i = 0; i < N; i++) { deltaA.row(i) -= peakAmps; }

      ScopedEigenMap<ArrayXXd> usefulCost(N, M, alloc);
      usefulCost =
          1 - (-deltaF.square() / mVarF - deltaA.square() / mVarA).exp();
      ScopedEigenMap<ArrayXXd> spuriousCost(N, M, alloc);
      spuriousCost = 1 - (1 - mDelta) * usefulCost;
      ScopedEigenMap<ArrayXXd> cost(N, M, alloc);
      ScopedEigenMap<ArrayXXb> useful(N, M, alloc);
      for (index i = 0; i < N; i++)
      {
        for (index j = 0; j < M; j++)
        {
          if (usefulCost(i, j) < spuriousCost(i, j))
          {
            cost(i, j) = std::abs(usefulCost(i, j));
            useful(i, j) = true;
          }
          else
          {
            cost(i, j) = spuriousCost(i, j);
            useful(i, j) = false;
          }
        }
      }
      ScopedEigenMap<ArrayXi> assignment(N, alloc);
      Munkres                 munkres(N, M, alloc);
      munkres.process(cost, assignment, alloc);
      for (index i = 0; i < N; i++)
      {
        index p = assignment(i);
        bool  aboveBirthThreshold =
            mPrevPeaks[asUnsigned(i)].logMag >
            birthThreshold(mPrevPeaks[asUnsigned(i)], mPrevMaxAmp);
        if (assignment(i) >= useful.cols()) continue;
        if (useful(i, assignment(i)) && mPrevTracks[asUnsigned(i)] > 0 &&
            mPrevPeaks[asUnsigned(i)].assigned)
        {
          for (index k = 0; k < mNumTracks; k++)
          {
            SineTrack& t = mTracks[asUnsigned(k)];
            if (t.trackId == mPrevTracks[asUnsigned(i)])
            {
              trackAssignment[asUnsigned(p)] = t.trackId;
              sinePeaks[asUnsigned(p)].assigned = true;
              t.assigned = true;
              push(t, sinePeaks[asUnsigned(p)]);
            }
          }
        }
        else if (aboveBirthThreshold && useful(i, assignment(i)) &&
                 !mPrevPeaks[asUnsigned(i)].assigned)
        {
          mLastTrackId = mLastTrackId + 1;
          SineTrack* newT = newTrack(mCurrentFrame - 1, mLastTrackId);
          if (newT)
          {
            push(*newT, mPrevPeaks[asUnsigned(i)]);
            push(*newT, sinePeaks[asUnsigned(p)]);
            trackAssignment[asUnsigned(p)] = newT->trackId;
          }
          sinePeaks[asUnsigned(p)].assigned = true;
        }
      }
    }
    // dying tracks
    for (index k = 0; k < mNumTracks; k++)
    {
      SineTrack& track = mTracks[asUnsigned(k)];
      if (track.active && !track.assigned)
      {
        track.active = false;
        track.endFrame = mCurrentFrame;
      }
    }
    for (size_t k = 0; k < trackAssignment.size(); k++)
      mPrevTracks[k] = trackAssignment[k];
    for (size_t k = 0; k < sinePeaks.size(); k++) mPrevPeaks[k] = sinePeaks[k];
    mNumPrev = M;
    mPrevMaxAmp = maxAmp;
  }

  double birthThreshold(SinePeak peak, double maxAmp)
  {
    return maxAmp + mBirthLowThreshold - mBirthRange +
           mBirthRange * std::pow(0.0075, peak.freq / 20000.0);
  }

  void assignGreedy(vector<SinePeak>& sinePeaks, double maxAmp,
                    Allocator& alloc)
  {
    using namespace std;
    index nActive = 0;
    for (index k = 0; k < mNumTracks; k++)
      if (mTracks[asUnsigned(k)].active) nActive++;
    rt::vector<tuple<double, SineTrack*, SinePeak*>> distances(0, alloc);
    distances.reserve(asUnsigned(nActive) * sinePeaks.size());
    for (index k = 0; k < mNumTracks; k++)
      mTracks[asUnsigned(k)].assigned = false;
    for (index k = 0; k < mNumTracks; k++)
    {
      SineTrack& track = mTracks[asUnsigned(k)];
      if (track.active)
      {
        const SinePeak& last = peakAt(track, track.count - 1);
        for (auto&& peak : sinePeaks)
        {
          double dist =
              1 - exp(-pow(last.freq - peak.freq, 2) / mVarF -
                      pow(last.logMag - peak.logMag, 2) / mVarA);
          distances.push_back(std::make_tuple(dist, &track, &peak));
        }
      }
    }

    sort(distances.begin(), distances.end(),
         [](tuple<double, SineTrack*, SinePeak*> const& t1,
            tuple<double, SineTrack*, SinePeak*> const& t2) {
           return get<0>(t1) < get<0>(t2);
         });

    for (auto&& pairing : distances)
    {
      if (!get<1>(pairing)->assigned && !get<2>(pairing)->assigned &&
          get<0>(pairing) <
              (1 - (1 - mDelta) * get<0>(pairing))) // useful vs spurious
      {
        push(*get<1>(pairing), *get<2>(pairing));
        get<1>(pairing)->assigned = true;
        get<2>(pairing)->assigned = true;
      }
    }
    // new tracks
    for (auto&& peak : sinePeaks)
    {
      if (!peak.assigned && peak.logMag > birthThreshold(peak, maxAmp))
      {
        SineTrack* t = newTrack(mCurrentFrame, mLastTrackId++);
        if (t) push(*t, peak);
      }
    }
    // diying tracks
    for (index k = 0; k < mNumTracks; k++)
    {
      SineTrack& track = mTracks[asUnsigned(k)];
      if (track.active && !track.assigned)
      {
        track.active = false;
        track.endFrame = mCurrentFrame;
      }
    }
  }

  index              mMaxPeaks;
  index              mHistory;
  index              mCapacity;
  index              mMinTrackLength{15};
  TrackCount         mCurrentFrame{0};
  vector<SineTrack>  mTracks; // mNumTracks of them, in birth order
  index              mNumTracks{0};
  vector<SinePeak>   mRing;   // mCapacity rings of mHistory peaks
  vector<index>      mFreeSlots;
  index              mNumFree{0};
  bool               mInitialized{false};
  vector<SinePeak>   mPrevPeaks;
  vector<TrackCount> mPrevTracks;
  index              mNumPrev{0};
  double mZetaA{0};
  double mVarA{0};
  double mZetaF{0};
  double mVarF{0};
  double mDelta{0};
  double mPrevMaxAmp{0};
  TrackCount mLastTrackId{1};
  double mBirthLowThreshold{-24.};
  double mBirthHighThreshold{-60.};
  double mBirthRange{36.};
  index  mEvictions{0};
  index  mDroppedBirths{0};
  index  mHighWaterTracks{0};
  index  mHistoryMisses{0};
};
} // namespace algorithm
} // namespace fluid
